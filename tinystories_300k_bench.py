#!/usr/bin/env python3
"""
tinystories_300k_bench.py

Strict `<= 300 KiB` (`307,200` B, incl. serialized lossless BPE & count-derived aux tables)
TinyStories benchmark for pure-integer, zero-FP, zero-backprop/zero-BPTT Tsetlin models:

  - `v33` *(pure Tsetlin)*: Sparse 2/3-tier depth-banded BS-CTM -> `SemFreq` binary tree
    + `H0-H3` POPCNT/Dirichlet induction (`tsetlin_v33_3_kernel.c`, 0 FP, 0 BP, 0 n-grams,
    0 hashes, deterministic OpenMP wave-synchronous training, adaptive `merge_mode=2`).
  - `v34` *(integer minGRU bridge)*: `minGRU-q8s8 -> SemFreq` binary tree + `H0-H3`
    (`tsetlin_v34_hybrid_kernel.c`, 0 FP, 0 cross-layer BPTT, within-layer diagonal RTRL
    + 1-step `TokEmb`, bottom-anchored `fine_l0=0`, AVX2 / ARM NEON dotprod).

Key design & audit-grade accounting:
  1. Single canonical data source (no silent `/tmp` fallback): streams official
     `roneneldan/TinyStories` `train` and `validation` splits (or explicit `--train-file` /
     `--val-file`), resets state on story boundaries (`\\n\\n`), and caches the exact
     tokenized `.u16` + BPE + `SemFreq` tree bundle in `--cache-dir` so `v33` and `v34`
     share the bit-exact same tokens, vocabulary, tree, and validation slice.
  2. Strictly lossless BPE round-trip verified on validation (`decode(encode(val)) == val`),
     reporting true lossless `BPB (nat64)` (uncalibrated, primary) alongside `bpb_cal`
     (9-point `tau` sweep, secondary), token `PPL`, and `Top-1` on `Val-12KB`, `Val-100KB`,
     and full `Val` (default `200 KB`).
  3. Exact byte-budget accounting: asserts `packed_total <= max_bytes` (default `307,200` B)
     and prints packed/ROM bytes, load-time derived RAM tables, and runtime state/ring RAM.
  4. Intra-epoch cosine step decay across shards (prevents single-epoch noise-floor plateau)
     and best-val (`nat64`) checkpointing; final eval, ablations (`W=256 noH3`, `noH`), and
     story rollouts run on the reloaded `eval_only=True` `int8` `.npz` bundle (also compatible
     with `cp1_chat_demo.py --mode chat`).
  5. Privacy-safe logs/JSON (records no hostnames, usernames, or hardware SKUs).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent
for _p in (str(ROOT), str(ROOT / "v28_scaling")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cp1_chat_demo import bpe_serialized_bytes, load_cp1_bundle, save_cp1_bundle
from tsetlin_lm_v33_2 import b5_pool, split_tree_tiers
from tsetlin_lm_v33_3 import (
    V333Model,
    build_exp_lut_q16,
    build_log_sig_lut_q9,
    extract_heldout_prompts,
    load_v333_kernel,
    score_rollout_metrics,
)
from tsetlin_lm_v33_binary import (
    build_binary_tree,
    build_ecoc_codes,
    build_sigmoid_lut_q16,
    build_tok_aux_tables,
)
from v33_3_fineweb_gate import fast_ppmi_svd_embeddings
from wt2_bpe1024 import TOKEN_RE, FastWordBoundaryBPE

CAP_300_KIB = 300 * 1024  # 307,200 bytes
_NON_ASCII_RE = re.compile(r"[^\n\x20-\x7e]")
_ASCII_BASE_SEED = "\n" + "".join(chr(c) for c in range(32, 127))
EOT_CHAR = "\x04"

DEFAULT_STORY_PROMPTS: tuple[str, ...] = (
    "Once upon a time,",
    "One day,",
    "Once upon a time, there was a little girl named Lily.",
    "Once upon a time, there was a little boy named Max.",
    "Once upon a time, there was a little dog named Spot.",
    "Lily and Max went to the park.",
)


# -------------------------------------------------------------------------
# 1. Text Normalization, Cosine Schedule & Tee Logger
# -------------------------------------------------------------------------

def fast_normalize_text(text: str, lowercase: bool = False) -> str:
    """Match `normalize_ascii` (printable ASCII 32..126 + newline, else space) at C speed."""
    out = _NON_ASCII_RE.sub(" ", text)
    return out.lower() if lowercase else out


def cosine_factor(step_idx: int, total_steps: int, min_ratio: float) -> float:
    """Smooth cosine decay from 1.0 (step 0) down to `min_ratio` (final step)."""
    if total_steps <= 1:
        return 1.0
    prog = min(1.0, max(0.0, float(step_idx) / float(total_steps - 1)))
    return float(min_ratio) + (1.0 - float(min_ratio)) * 0.5 * (1.0 + math.cos(math.pi * prog))


class _Tee:
    def __init__(self, log_path: Path | None, append: bool = False):
        self.log_path = log_path
        if log_path is not None:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            if log_path.exists() and not append:
                log_path.unlink()

    def write(self, msg: str = "") -> None:
        print(msg, flush=True)
        if self.log_path is not None:
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(msg + "\n")


# -------------------------------------------------------------------------
# 2. Canonical TinyStories Loader & Deterministic Cache
# -------------------------------------------------------------------------

def _iter_stories_hf(split: str):
    from datasets import load_dataset
    ds = load_dataset("roneneldan/TinyStories", split=split, streaming=True)
    for row in ds:
        txt = str(row.get("text", "")).strip()
        if txt:
            yield txt


def _iter_stories_file(path: Path):
    buf: list[str] = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.rstrip("\r\n")
            if s == "":
                if buf:
                    blk = "\n".join(buf).strip()
                    if blk:
                        yield blk
                    buf.clear()
            else:
                buf.append(s)
    if buf:
        blk = "\n".join(buf).strip()
        if blk:
            yield blk


def _serialize_bpe(bpe: FastWordBoundaryBPE) -> dict[str, np.ndarray]:
    v_blobs = [s.encode("utf-8") for s in bpe.vocab]
    v_offs = np.zeros(len(v_blobs) + 1, dtype=np.int32)
    v_offs[1:] = np.cumsum([len(b) for b in v_blobs])
    v_raw = np.frombuffer(b"".join(v_blobs), dtype=np.uint8)
    merges = (
        np.asarray(bpe.merges, dtype=np.uint16).reshape(-1, 2)
        if bpe.merges
        else np.zeros((0, 2), dtype=np.uint16)
    )
    return {"v_raw": v_raw, "v_offs": v_offs, "merges": merges}


def _deserialize_bpe(z: Any) -> FastWordBoundaryBPE:
    v_raw = bytes(z["v_raw"].tolist())
    v_offs = z["v_offs"].tolist()
    vocab = [v_raw[v_offs[i] : v_offs[i + 1]].decode("utf-8") for i in range(len(v_offs) - 1)]
    merges = [(int(a), int(b)) for a, b in z["merges"].tolist()]
    bpe = FastWordBoundaryBPE(len(vocab))
    bpe.vocab = vocab
    bpe.merges = merges
    bpe.merge_rank = {p: i for i, p in enumerate(merges)}
    base_len = len(vocab) - len(merges)
    bpe.char_to_id = {vocab[i]: i for i in range(base_len)}
    return bpe


def _detect_eot_id(vocab: list[str]) -> int:
    try:
        return int(vocab.index(EOT_CHAR))
    except ValueError:
        return -1


def _encode_stories_eot(
    stories: list[str],
    bpe: FastWordBoundaryBPE,
    eot_id: int,
    trailing_eot: bool = False,
) -> np.ndarray:
    """Encode normalized stories as `[eot_id] + bpe(s)` without merging across boundaries."""
    out: list[int] = []
    enc = bpe._encode_chunk
    for s in stories:
        out.append(eot_id)
        for chunk in TOKEN_RE.findall(s):
            out.extend(enc(chunk))
    if trailing_eot:
        out.append(eot_id)
    return np.asarray(out, dtype=np.uint16)


def _make_reset_mask(ids: np.ndarray, nl_id: int, enabled: bool, eot_id: int = -1) -> np.ndarray:
    rst = np.zeros(len(ids), dtype=np.uint8)
    if not enabled or len(ids) < 2:
        return rst
    if eot_id >= 0:
        rst[1:] = (ids[1:] == eot_id).astype(np.uint8)
        return rst
    if len(ids) >= 3 and nl_id >= 0:
        rst[2:] = ((ids[1:-1] == nl_id) & (ids[:-2] == nl_id)).astype(np.uint8)
    return rst


def _shuffle_story_stream(ids: np.ndarray, nl_id: int, seed: int, eot_id: int = -1) -> np.ndarray:
    """Deterministically permute complete stories without rebuilding cache."""
    n = len(ids)
    if eot_id >= 0:
        if n < 8:
            return ids
        cuts = np.nonzero(ids == eot_id)[0]
        if len(cuts) < 3:
            return ids
        n_perm = len(cuts) - 1
        order = np.random.default_rng(seed).permutation(n_perm)
        out = np.empty(n, dtype=np.uint16)
        pos = int(cuts[0])
        if pos > 0:
            out[:pos] = ids[:pos]
        for idx in order.tolist():
            s, e = int(cuts[idx]), int(cuts[idx + 1])
            ln = e - s
            out[pos : pos + ln] = ids[s:e]
            pos += ln
        tail_s = int(cuts[-1])
        if tail_s < n:
            out[pos : pos + (n - tail_s)] = ids[tail_s:n]
        return out

    if n < 8 or nl_id < 0:
        return ids
    cuts = np.nonzero((ids[:-2] == nl_id) & (ids[1:-1] == nl_id) & (ids[2:] != nl_id))[0] + 2
    if len(cuts) < 2:
        return ids
    starts = np.empty(len(cuts) + 1, dtype=np.int64)
    starts[0] = 0
    starts[1:] = cuts
    ends = np.empty(len(cuts) + 1, dtype=np.int64)
    ends[:-1] = cuts
    ends[-1] = n
    has_partial_tail = not (
        (ends[-1] - starts[-1] >= 2)
        and int(ids[ends[-1] - 1]) == nl_id
        and int(ids[ends[-1] - 2]) == nl_id
    )
    n_perm = len(starts) - 1 if has_partial_tail else len(starts)
    if n_perm < 2:
        return ids
    order = np.random.default_rng(seed).permutation(n_perm)
    out = np.empty(n, dtype=np.uint16)
    pos = 0
    for idx in order.tolist():
        s, e = int(starts[idx]), int(ends[idx])
        ln = e - s
        out[pos : pos + ln] = ids[s:e]
        pos += ln
    if has_partial_tail:
        s, e = int(starts[-1]), int(ends[-1])
        out[pos : pos + (e - s)] = ids[s:e]
    return out


def _prefix_for_bytes(ids: np.ndarray, bpe: FastWordBoundaryBPE, target_bytes: int) -> tuple[np.ndarray, int]:
    """Return shortest token prefix whose exact decoded UTF-8 length >= target_bytes."""
    vocab = bpe.vocab
    tot = 0
    cut = len(ids)
    for i, t in enumerate(ids.tolist()):
        tot += len(vocab[int(t)].encode("utf-8"))
        if tot >= target_bytes:
            cut = i + 1
            break
    sub = np.ascontiguousarray(ids[:cut], dtype=np.uint16)
    return sub, int(tot)


def load_or_prepare_tinystories(
    vocab_size: int,
    lowercase: bool,
    train_tokens: int,
    val_bytes_target: int,
    bpe_sample_chars: int,
    svd_tokens: int,
    cache_dir: Path,
    train_file: Path | None,
    val_file: Path | None,
    rebuild_cache: bool,
    tee: _Tee,
    use_eot: bool = False,
) -> dict[str, Any]:
    """Load or build strictly disjoint TinyStories train/val `.u16` + BPE + SemFreq tree."""
    case_tag = "lower" if lowercase else "mixed"
    eot_sfx = "_eot" if use_eot else ""
    src_tag = (
        f"file_{train_file.stem}"
        if train_file is not None
        else "hf_TinyStories"
    )
    key = f"ts300k_{src_tag}_v{vocab_size}_{case_tag}{eot_sfx}_tr{train_tokens}_vb{val_bytes_target}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    tr_path = cache_dir / f"{key}.train.u16"
    meta_path = cache_dir / f"{key}.meta.npz"

    if (not rebuild_cache) and tr_path.exists() and meta_path.exists():
        t0 = time.time()
        z = np.load(meta_path, allow_pickle=False)
        bpe = _deserialize_bpe(z)
        tr_ids = np.ascontiguousarray(np.fromfile(tr_path, dtype=np.uint16), dtype=np.uint16)
        va_ids = np.ascontiguousarray(z["va_ids"], dtype=np.uint16)
        va_bytes = int(z["va_bytes"])
        tr_bytes = int(z["tr_bytes"])
        n_tr_stories = int(z["n_tr_stories"])
        n_va_stories = int(z["n_va_stories"])
        emb = np.ascontiguousarray(z["emb"], dtype=np.float32)
        tree = {
            "kind": "sem_freq",
            "V": int(z["tree_V"]),
            "n_nodes": int(z["tree_nn"]),
            "MD": int(z["tree_MD"]),
            "avg_len": float(z["tree_avg"]),
            "child_l": np.ascontiguousarray(z["child_l"], dtype=np.int32),
            "child_r": np.ascontiguousarray(z["child_r"], dtype=np.int32),
            "path_len": np.ascontiguousarray(z["path_len"], dtype=np.uint8),
            "path_nodes": np.ascontiguousarray(z["path_nodes"], dtype=np.int32),
            "path_bits": np.ascontiguousarray(z["path_bits"], dtype=np.uint8),
            "bias_init_q6": np.ascontiguousarray(z["bias_init_q6"], dtype=np.int32),
        }
        eot_id = int(z["eot_id"]) if "eot_id" in z.files else _detect_eot_id(bpe.vocab)
        aux = {
            "tok_c64": np.ascontiguousarray(z["tok_c64"], dtype=np.uint64),
            "tok_bloom": np.ascontiguousarray(z["tok_bloom"], dtype=np.uint16),
            "is_content": np.ascontiguousarray(z["is_content"], dtype=np.uint8),
            "tok_tier": np.ascontiguousarray(z["tok_tier"], dtype=np.uint8),
            "parity_toks": np.ascontiguousarray(z["parity_toks"], dtype=np.uint16),
            "nl_id": int(z["nl_id"]),
            "eot_id": int(eot_id),
        }
        eot_note = f" eot_id={eot_id}" if eot_id >= 0 else ""
        tee.write(
            f"[Data] Loaded cached {key} in {time.time() - t0:.2f}s | "
            f"V={len(bpe.vocab)} ({bpe_serialized_bytes(bpe)} B BPE{eot_note}) | "
            f"train={len(tr_ids):,} toks ({tr_bytes/1e6:.2f} MB, {tr_bytes/max(1,len(tr_ids)):.3f} B/tok, "
            f"{n_tr_stories:,} stories) | val={len(va_ids):,} toks ({va_bytes:,} B, {n_va_stories:,} stories)"
        )
        return {
            "source": f"{'file' if train_file else 'hf:roneneldan/TinyStories'} ({case_tag}{'+eot' if eot_id >= 0 else ''})",
            "bpe": bpe, "tr_ids": tr_ids, "va_ids": va_ids,
            "tr_bytes": tr_bytes, "va_bytes": va_bytes,
            "n_tr_stories": n_tr_stories, "n_va_stories": n_va_stories,
            "emb": emb, "tree": tree, "aux": aux,
        }

    t0 = time.time()
    if (train_file is None) != (val_file is None):
        raise ValueError("Specify both --train-file and --val-file together, or omit both to stream HuggingFace.")
    src_desc = f"file:{train_file.name}+{val_file.name}" if train_file is not None else "hf:roneneldan/TinyStories"
    tee.write(
        f"[Data] Streaming {src_desc} ({case_tag}{'+eot' if use_eot else ''}) "
        f"-> target train={train_tokens:,} toks, val>={val_bytes_target:,} B..."
    )

    # 1. Validation split (strictly disjoint)
    va_iter = _iter_stories_file(val_file) if val_file is not None else _iter_stories_hf("validation")
    va_parts: list[str] = []
    va_bytes = 0
    for raw in va_iter:
        s = fast_normalize_text(raw, lowercase=lowercase).strip()
        if len(s) < 20:
            continue
        if use_eot:
            va_parts.append(s)
            va_bytes += len(s) + 1
        else:
            blk = s + "\n\n"
            va_parts.append(blk)
            va_bytes += len(blk)
        if va_bytes >= val_bytes_target:
            break
    if not va_parts:
        raise RuntimeError("Validation split yielded zero usable stories.")
    n_va_stories = len(va_parts)
    if use_eot:
        va_txt = "".join(EOT_CHAR + s for s in va_parts) + EOT_CHAR
    else:
        va_txt = "".join(va_parts)
    va_bytes = len(va_txt.encode("utf-8"))

    # 2. Train split: collect BPE warmup sample first, then encode stream directly into uint16 chunks
    tr_iter = _iter_stories_file(train_file) if train_file is not None else _iter_stories_hf("train")
    seed_parts: list[str] = []
    seed_chars = 0
    n_tr_stories = 0
    for raw in tr_iter:
        s = fast_normalize_text(raw, lowercase=lowercase).strip()
        if len(s) < 20:
            continue
        if use_eot:
            seed_parts.append(s)
            seed_chars += len(s) + 1
        else:
            blk = s + "\n\n"
            seed_parts.append(blk)
            seed_chars += len(blk)
        n_tr_stories += 1
        if seed_chars >= bpe_sample_chars:
            break
    if not seed_parts:
        raise RuntimeError("Train split yielded zero usable stories.")

    seed_txt = "\n".join(seed_parts) if use_eot else "".join(seed_parts)
    # Seed all printable ASCII symbols once (only valid base chars) so encode/decode is 100pct lossless.
    # In --use-eot mode, isolate EOT_CHAR between newlines so it becomes a single atomic base token (never merged).
    base_seed = _ASCII_BASE_SEED.lower() if lowercase else _ASCII_BASE_SEED
    bpe = FastWordBoundaryBPE(target_vocab=vocab_size)
    tb = time.time()
    if use_eot:
        bpe.train(seed_txt + "\n" + EOT_CHAR + "\n" + base_seed)
    else:
        bpe.train(seed_txt + "\n" + base_seed)
    V = len(bpe.vocab)
    assert V == vocab_size, f"Expected vocab_size={vocab_size}, got {V}"
    eot_id = _detect_eot_id(bpe.vocab) if use_eot else -1
    if use_eot:
        assert eot_id >= 0 and bpe.vocab[eot_id] == EOT_CHAR
        assert all(EOT_CHAR not in tok for i, tok in enumerate(bpe.vocab) if i != eot_id), (
            "EOT_CHAR unexpectedly participated in a BPE merge!"
        )
    bpe_b = bpe_serialized_bytes(bpe)
    eot_note = f", eot_id={eot_id}" if eot_id >= 0 else ""
    tee.write(
        f"[Data] Trained lossless BPE V={V} ({bpe_b} B{eot_note}) on "
        f"{len(seed_txt)/1e6:.2f} MB train text in {time.time() - tb:.1f}s"
    )

    if use_eot:
        va_ids = _encode_stories_eot(va_parts, bpe, eot_id, trailing_eot=True)
    else:
        va_ids = np.ascontiguousarray(bpe.encode(va_txt), dtype=np.uint16)
    va_dec = bpe.decode(va_ids)
    assert va_dec == va_txt, "Validation BPE round-trip mismatch! Check ASCII normalization."
    assert len(va_dec.encode("utf-8")) == va_bytes

    enc_chunks: list[np.ndarray] = []
    tok_tot = 0
    tr_bytes = 0
    next_report = 5_000_000
    if use_eot:
        enc_buf: list[str] = list(seed_parts)
        enc_buf_len = seed_chars
        seed_parts.clear()
        del seed_txt
    else:
        seed_parts.clear()
        enc_buf = [seed_txt]
        enc_buf_len = len(seed_txt)
        del seed_txt

    def _flush_buf() -> bool:
        nonlocal tok_tot, tr_bytes, enc_buf_len, next_report
        if not enc_buf:
            return False
        if use_eot:
            stories_blk = list(enc_buf)
            enc_buf.clear()
            enc_buf_len = 0
            arr = _encode_stories_eot(stories_blk, bpe, eot_id, trailing_eot=False)
            full_bytes = sum(len(s.encode("utf-8")) + 1 for s in stories_blk)
        else:
            text_blk = "".join(enc_buf)
            enc_buf.clear()
            enc_buf_len = 0
            arr = np.ascontiguousarray(bpe.encode(text_blk), dtype=np.uint16)
            full_bytes = len(text_blk.encode("utf-8"))
        if tok_tot + len(arr) >= train_tokens:
            keep = train_tokens - tok_tot
            arr = np.ascontiguousarray(arr[:keep], dtype=np.uint16)
            enc_chunks.append(arr)
            tok_tot += len(arr)
            tr_bytes += sum(len(bpe.vocab[int(t)].encode("utf-8")) for t in arr.tolist())
            return True
        enc_chunks.append(arr)
        tok_tot += len(arr)
        tr_bytes += full_bytes
        if tok_tot >= next_report:
            tee.write(f"[Data]   encoded {tok_tot/1e6:.2f}/{train_tokens/1e6:.2f}M train toks ({time.time() - t0:.1f}s)")
            next_report += 5_000_000
        return False

    done = _flush_buf()
    if not done:
        for raw in tr_iter:
            s = fast_normalize_text(raw, lowercase=lowercase).strip()
            if len(s) < 20:
                continue
            if use_eot:
                enc_buf.append(s)
                enc_buf_len += len(s) + 1
            else:
                blk = s + "\n\n"
                enc_buf.append(blk)
                enc_buf_len += len(blk)
            n_tr_stories += 1
            if enc_buf_len >= 2_000_000:
                if _flush_buf():
                    break
        if tok_tot < train_tokens and enc_buf:
            _flush_buf()

    tr_ids = np.ascontiguousarray(np.concatenate(enc_chunks), dtype=np.uint16)
    enc_chunks.clear()
    if len(tr_ids) < train_tokens:
        tee.write(f"[Data] Note: stream ended at {len(tr_ids):,} toks (< requested {train_tokens:,}).")

    # 3. Train-only PPMI-SVD embeddings + SemFreq tree + aux tables
    ts = time.time()
    svd_slice = tr_ids[: min(len(tr_ids), svd_tokens)]
    emb, counts = fast_ppmi_svd_embeddings(svd_slice, V, dim=min(128, V - 32), k_ctx=min(256, V), seed=3301)
    emb = np.ascontiguousarray(emb, dtype=np.float32)
    assert np.isfinite(emb).all(), "Non-finite value in PPMI-SVD embeddings!"
    tok_bloom, is_content, tok_tier, _, parity_toks, nl_id = build_tok_aux_tables(V, counts, bpe.vocab)
    c64_u64, _, _ = build_ecoc_codes(emb, counts, 64, "simhash", seed=3311)
    tok_c64 = np.ascontiguousarray(c64_u64[:, 0], dtype=np.uint64)
    tree = build_binary_tree(emb, counts, "sem_freq", max_depth=22)
    aux = {
        "tok_c64": tok_c64, "tok_bloom": tok_bloom, "is_content": is_content,
        "tok_tier": tok_tier, "parity_toks": parity_toks, "nl_id": int(nl_id),
        "eot_id": int(eot_id),
    }

    # 4. Persist cache for instant reuse across v33 / v34 / repeat runs
    tr_ids.tofile(tr_path)
    meta_blob: dict[str, Any] = {
        **_serialize_bpe(bpe),
        "va_ids": va_ids,
        "va_bytes": np.array(va_bytes, dtype=np.int64),
        "tr_bytes": np.array(tr_bytes, dtype=np.int64),
        "n_tr_stories": np.array(n_tr_stories, dtype=np.int64),
        "n_va_stories": np.array(n_va_stories, dtype=np.int64),
        "emb": emb,
        "tree_V": np.array(tree["V"], dtype=np.int32),
        "tree_nn": np.array(tree["n_nodes"], dtype=np.int32),
        "tree_MD": np.array(tree["MD"], dtype=np.int32),
        "tree_avg": np.array(tree["avg_len"], dtype=np.float64),
        "child_l": np.ascontiguousarray(tree["child_l"], dtype=np.int32),
        "child_r": np.ascontiguousarray(tree["child_r"], dtype=np.int32),
        "path_len": np.ascontiguousarray(tree["path_len"], dtype=np.uint8),
        "path_nodes": np.ascontiguousarray(tree["path_nodes"], dtype=np.int32),
        "path_bits": np.ascontiguousarray(tree["path_bits"], dtype=np.uint8),
        "bias_init_q6": np.ascontiguousarray(tree["bias_init_q6"], dtype=np.int32),
        "tok_c64": tok_c64,
        "tok_bloom": np.ascontiguousarray(tok_bloom, dtype=np.uint16),
        "is_content": np.ascontiguousarray(is_content, dtype=np.uint8),
        "tok_tier": np.ascontiguousarray(tok_tier, dtype=np.uint8),
        "parity_toks": np.ascontiguousarray(parity_toks, dtype=np.uint16),
        "nl_id": np.array(int(nl_id), dtype=np.int32),
        "eot_id": np.array(int(eot_id), dtype=np.int32),
    }
    np.savez(meta_path, **meta_blob)
    tee.write(
        f"[Data] Ready in {time.time() - t0:.1f}s (SVD+tree {time.time() - ts:.1f}s) | "
        f"SemFreq MD={tree['MD']} avg_depth={tree['avg_len']:.2f} | "
        f"train={len(tr_ids):,} toks ({tr_bytes/1e6:.2f} MB, {tr_bytes/max(1,len(tr_ids)):.3f} B/tok, "
        f"{n_tr_stories:,} stories) | val={len(va_ids):,} toks ({va_bytes:,} B, lossless=OK)"
    )
    return {
        "source": f"{src_desc} ({case_tag}{'+eot' if eot_id >= 0 else ''})",
        "bpe": bpe, "tr_ids": tr_ids, "va_ids": va_ids,
        "tr_bytes": tr_bytes, "va_bytes": va_bytes,
        "n_tr_stories": n_tr_stories, "n_va_stories": n_va_stories,
        "emb": emb, "tree": tree, "aux": aux,
    }


# -------------------------------------------------------------------------
# 3. Tree-Aware <= 300 KiB Auto-Packers & Exact Byte Accounting
# -------------------------------------------------------------------------

def safe_b5_pool(C: int, lm: int = 2) -> list[tuple[int, int, int, int]]:
    """Balanced B5 clause pool that avoids banker's-rounding collapse on small C (e.g. 64..384)."""
    assert C >= 64 and C % 64 == 0, f"C must be positive multiple of 64 (got {C})"
    if C >= 512:
        return b5_pool(C, lm)
    nb = C // 64
    if nb == 1:
        return [(64, 0, 12, lm)]
    if nb == 2:
        return [(64, 0, 4, lm), (64, 0, 12, lm)]
    if nb == 3:
        return [(64, 0, 4, lm), (64, 0, 8, lm), (64, 0, 12, lm)]
    if nb == 4:
        return [(64, 0, 4, lm), (64, 0, 8, lm), (64, 0, 12, lm), (64, 19, 23, lm)]
    if nb == 5:
        return [(64, 0, 4, lm), (64, 0, 8, lm), (64, 0, 12, lm), (64, 12, 19, lm), (64, 19, 23, lm)]
    # nb == 6 (384) or nb == 7 (448)
    c_t1 = 128
    c_t12 = 64 if nb == 6 else 128
    return [(c_t1, 0, 4, lm), (c_t12, 0, 8, lm), (64, 0, 12, lm), (64, 12, 19, lm), (64, 19, 23, lm)]


def safe_b5_nested_multi(cuts_c: list[int], lm: int = 2) -> list[tuple[int, int, int, int]]:
    prev = 0
    spec: list[tuple[int, int, int, int]] = []
    for c in sorted(set(cuts_c)):
        assert c > prev and (c - prev) % 64 == 0, f"Invalid nested cutoff {c} after {prev}"
        spec.extend(safe_b5_pool(c - prev, lm))
        prev = c
    return spec


def _v33_band_hyper(C: int) -> tuple[int, int]:
    """Scale-matched (w_rsh, step_w) following v33.3 / CP-1 conventions."""
    if C >= 2048:
        return 4, 20
    if C >= 512:
        return 3, 28
    return 2, 36


def _v33_extra_aux_bytes(V: int, aux: dict[str, Any]) -> int:
    """Count-derived static aux tables not included inside `V333Model.footprint_bytes()`."""
    return int(V + V + len(aux["parity_toks"]) * 2)  # is_content[V] + tok_tier[V] + parity_toks


def _v33_fixed_bytes(V: int, tree: dict[str, Any], head_mask: int) -> int:
    nn = int(tree["n_nodes"])
    MD = int(tree["MD"])
    fixed = nn * 4 + V * 8 + (3 if head_mask < 0 else 5) * MD * 2
    if head_mask >= 0 and (head_mask & 8):
        fixed += nn
    fixed += nn * 2  # b8 as int16 across all bands
    return int(fixed)


def pick_v33_config(
    V: int,
    tree: dict[str, Any],
    aux: dict[str, Any],
    bpe_bytes: int,
    max_bytes: int,
    budget_mode: str,
    head_mask: int,
    share_b2: bool,
    clauses_override: str | None,
    w_rsh_override: str | None = None,
) -> tuple[tuple[int, ...], list[dict[str, Any]], str]:
    """Build exact 2- or 3-tier v33.3 clause config fitting strictly inside `max_bytes`."""
    overhead = (bpe_bytes + _v33_extra_aux_bytes(V, aux)) if budget_mode == "strict" else 0
    model_cap = max_bytes - overhead
    fixed = _v33_fixed_bytes(V, tree, head_mask)
    if model_cap <= fixed + 4096:
        raise ValueError(f"Budget {max_bytes} B too small for v33 V={V} (overhead={overhead}, fixed={fixed})")

    if V <= 256:
        cuts: tuple[int, ...] = (4,)
    else:
        cuts = (4, 8)
    bs = split_tree_tiers(tree, cuts)
    nb_list = [int(x) for x in bs["n_nodes_b"]]
    # Guard against degenerate empty fine band
    if len(cuts) == 2 and nb_list[2] == 0:
        cuts = (4,)
        bs = split_tree_tiers(tree, cuts)
        nb_list = [int(x) for x in bs["n_nodes_b"]]

    def _w_bytes(cs: list[int]) -> int:
        tot = fixed + nb_list[0] * cs[0] + cs[0] * 4
        if len(cs) >= 2:
            tot += nb_list[1] * cs[1]
        if len(cs) == 3:
            tot += nb_list[2] * cs[2] + (0 if share_b2 else cs[2] * 4)
        return tot

    if clauses_override:
        cs = [int(x.strip()) for x in clauses_override.split(",") if x.strip()]
        assert len(cs) == len(nb_list), f"Expected {len(nb_list)} clause counts for cuts={cuts}, got {cs}"
        for c in cs:
            assert c >= 64 and c % 64 == 0, f"Clause counts must be multiples of 64, got {cs}"
        assert cs[1] <= cs[0], f"Band 1 shares prefix from band 0, need C1 <= C0 (got {cs})"
        if len(cs) == 3 and share_b2:
            assert cs[2] <= cs[0], f"Band 2 shares prefix from band 0, need C2 <= C0 (got {cs})"
    elif len(nb_list) == 2:
        best_score = -1.0
        cs = [1024, 512]
        for c0 in range(1536, 4097, 512):
            rem = model_cap - (fixed + nb_list[0] * c0 + c0 * 4)
            if rem < nb_list[1] * 128:
                continue
            c1 = min(c0, (rem // max(1, nb_list[1]) // 64) * 64)
            if c1 < 128:
                continue
            # Prefer high total weight utilization with rich C1 (d>=4 governs most bits) and strong C0
            sc = (nb_list[0] * c0 + nb_list[1] * c1) + 4.0 * c1 + 0.5 * min(c0, 3072)
            if sc > best_score:
                best_score = sc
                cs = [c0, c1]
    else:
        best_score = -1.0
        cs = [1024, 256, 128]
        n0, n1, n2 = nb_list
        # At V<=512 on TinyStories, d0..7 carries ~93pct of total BPB; bias clauses toward b0/b1
        target_ratio = 5.0 if V <= 512 else 2.5
        for c0 in (3072, 2560, 2048, 3584, 4096, 1536, 1024):
            for c1 in range(256, min(c0, 1536) + 1, 64):
                base = fixed + n0 * c0 + c0 * 4 + n1 * c1
                rem = model_cap - base
                denom = n2 + (0 if share_b2 else 4)
                if rem < denom * 128:
                    continue
                c2 = min(c1, (rem // max(1, denom) // 64) * 64)
                if c2 < 128:
                    continue
                if share_b2 and c2 > c0:
                    continue
                used = base + denom * c2
                ratio = float(c1) / float(c2)
                bal_pen = abs(ratio - target_ratio) * 6000.0
                c2_bonus = 3000.0 if c2 == 192 else (1500.0 if c2 == 256 else 0.0)
                c0_bonus = 5000.0 if c0 in (2560, 3072) else (3000.0 if c0 == 2048 else 0.0)
                sc = float(used) - bal_pen + c2_bonus + c0_bonus
                if sc > best_score:
                    best_score = sc
                    cs = [c0, c1, c2]

    assert _w_bytes(cs) <= model_cap, f"v33 config {cs} exceeds budget: {_w_bytes(cs)} > {model_cap}"
    hyp = [_v33_band_hyper(c) for c in cs]
    wrs = [h[0] for h in hyp]
    sws = [h[1] for h in hyp]
    if w_rsh_override:
        ov = [int(x.strip()) for x in w_rsh_override.split(",") if x.strip()]
        assert len(ov) == len(cs), f"Expected {len(cs)} w_rsh values, got {ov}"
        wrs = ov

    if len(cs) == 2:
        cfgs = [
            dict(C=cs[0], pool=safe_b5_nested_multi([cs[1], cs[0]]), w_rsh=wrs[0], step_w=sws[0]),
            dict(C=cs[1], share_from=0, share_ta_cred=1, w_rsh=wrs[1], step_w=sws[1]),
        ]
        pname = f"2t_{cs[0]}s_{cs[1]}"
    else:
        nested = [cs[2], cs[1], cs[0]] if share_b2 else [cs[1], cs[0]]
        b2 = (
            dict(C=cs[2], share_from=0, share_ta_cred=0, w_rsh=wrs[2], step_w=sws[2])
            if share_b2
            else dict(C=cs[2], pool=safe_b5_pool(cs[2]), w_rsh=wrs[2], step_w=sws[2])
        )
        cfgs = [
            dict(C=cs[0], pool=safe_b5_nested_multi(nested), w_rsh=wrs[0], step_w=sws[0]),
            dict(C=cs[1], share_from=0, share_ta_cred=1, w_rsh=wrs[1], step_w=sws[1]),
            b2,
        ]
        pname = f"3t_{cs[0]}s_{cs[1]}_{cs[2]}{'s' if share_b2 else ''}"
    return cuts, cfgs, pname


def pick_v334_config(
    V: int,
    tree: dict[str, Any],
    aux: dict[str, Any],
    bpe_bytes: int,
    max_bytes: int,
    budget_mode: str,
    head_mask: int,
    xor_ctx: int,
    pop_nw: int,
    pop_mode: int,
    pop_z: int,
    pop_t_inc: int,
    share_b2: bool,
    and_override: str | None,
    pop_override: str | None,
    w_rsh_override: str | None = None,
) -> tuple[tuple[int, ...], list[dict[str, Any]], str]:
    """Build exact 2- or 3-tier v33.4 (L<=2 + Signed Ternary-POPCNT + VSA-XOR) config <= max_bytes."""
    from tsetlin_lm_v33_4 import (
        pop_slot_nested_multi,
        pop_slot_pool,
        safe_b5_nested_multi_v334,
        safe_b5_pool_v334,
    )

    overhead = (bpe_bytes + _v33_extra_aux_bytes(V, aux)) if budget_mode == "strict" else 0
    model_cap = max_bytes - overhead
    fixed = _v33_fixed_bytes(V, tree, head_mask)
    if model_cap <= fixed + 4096:
        raise ValueError(f"Budget {max_bytes} B too small for v334 V={V} (overhead={overhead}, fixed={fixed})")

    cuts: tuple[int, ...] = (4,) if V <= 256 else (4, 8)
    bs = split_tree_tiers(tree, cuts)
    nb_list = [int(x) for x in bs["n_nodes_b"]]
    if len(cuts) == 2 and nb_list[2] == 0:
        cuts = (4,)
        bs = split_tree_tiers(tree, cuts)
        nb_list = [int(x) for x in bs["n_nodes_b"]]
    n_bands = len(nb_list)
    pop_b = pop_nw * 16 + pop_nw + 1  # 18 B/clause (nw=1) or 35 B/clause (nw=2)

    def _w_bytes(ca: list[int], cp: list[int]) -> int:
        tot = fixed + nb_list[0] * (ca[0] + cp[0]) + ca[0] * 4 + cp[0] * pop_b
        if n_bands >= 2:
            tot += nb_list[1] * (ca[1] + cp[1])
        if n_bands == 3:
            tot += nb_list[2] * (ca[2] + cp[2]) + (0 if share_b2 else (ca[2] * 4 + cp[2] * pop_b))
        return int(tot)

    def _parse_list(s: str | None) -> list[int] | None:
        if not s:
            return None
        vals = [int(x.strip()) for x in s.split(",") if x.strip()]
        assert len(vals) == n_bands, f"Expected {n_bands} counts for cuts={cuts}, got {vals}"
        return vals

    ca_ov = _parse_list(and_override)
    cp_ov = _parse_list(pop_override)

    if ca_ov is not None and cp_ov is not None:
        ca, cp = ca_ov, cp_ov
    elif cp_ov is not None and all(x == 0 for x in cp_ov):
        # Pure L<=2 (with xor_ctx toggle): mirror pick_v33_config geometry
        _, cfgs33, _ = pick_v33_config(
            V, tree, aux, bpe_bytes, max_bytes, budget_mode, head_mask, share_b2, and_override, None
        )
        ca = [int(c["C"]) for c in cfgs33]
        cp = [0] * n_bands
    elif ca_ov is not None and all(x == 0 for x in ca_ov):
        # Pure Signed Ternary-POPCNT auto-packer
        ca = [0] * n_bands
        cp = [512, 256, 128][:n_bands]
        best_sc = -1.0
        if n_bands == 2:
            n0, n1 = nb_list
            for p0 in range(512, 2561, 64):
                rem = model_cap - (fixed + n0 * p0 + p0 * pop_b)
                if rem < n1 * 64:
                    continue
                p1 = min(p0, (rem // max(1, n1) // 64) * 64)
                if p1 < 64:
                    continue
                used = _w_bytes(ca, [p0, p1])
                sc = float(used) + 4.0 * p1
                if sc > best_sc:
                    best_sc = sc
                    cp = [p0, p1]
        else:
            n0, n1, n2 = nb_list
            target_ratio = 4.5 if V <= 512 else 2.5
            for p0 in range(768, 2561, 128):
                for p1 in range(256, min(p0, 1280) + 1, 64):
                    base = fixed + n0 * p0 + p0 * pop_b + n1 * p1
                    rem = model_cap - base
                    denom = n2 + (0 if share_b2 else pop_b)
                    if rem < denom * 64:
                        continue
                    p2 = min(p1, (rem // max(1, denom) // 64) * 64)
                    if p2 < 64:
                        continue
                    used = base + denom * p2
                    ratio = float(p1) / float(p2)
                    sc = float(used) - abs(ratio - target_ratio) * 5000.0 + (3000.0 if p2 == 192 else 0.0)
                    if sc > best_sc:
                        best_sc = sc
                        cp = [p0, p1, p2]
    else:
        # Balanced Hybrid (L<=2 + Signed Ternary-POPCNT): ~60-70pct AND, ~30-40pct POPCNT
        ca = [1024, 256, 128][:n_bands]
        cp = [256, 128, 64][:n_bands]
        best_sc = -1.0
        if n_bands == 2:
            n0, n1 = nb_list
            for p0 in (256, 384, 512, 640, 768):
                for a0 in range(512, 2561, 128):
                    rem = model_cap - (fixed + n0 * (a0 + p0) + a0 * 4 + p0 * pop_b)
                    if rem < n1 * 128:
                        continue
                    c1 = min(a0 + p0, (rem // max(1, n1) // 64) * 64)
                    p1 = min(p0, max(64, ((c1 * 3) // 8 // 64) * 64))
                    a1 = min(a0, c1 - p1)
                    if a1 < 64:
                        continue
                    used = _w_bytes([a0, a1], [p0, p1])
                    if used <= model_cap and float(used) + 3.0 * (a1 + p1) > best_sc:
                        best_sc = float(used) + 3.0 * (a1 + p1)
                        ca, cp = [a0, a1], [p0, p1]
        else:
            n0, n1, n2 = nb_list
            target_ratio = 4.5 if V <= 512 else 2.5
            for p0 in (512, 640, 768, 384):
                for a0 in range(1536, 2561, 64):
                    for p1 in range(256, min(p0, 512) + 1, 64):
                        for a1 in range(384, min(a0, 768) + 1, 64):
                            base = fixed + n0 * (a0 + p0) + a0 * 4 + p0 * pop_b + n1 * (a1 + p1)
                            rem = model_cap - base
                            if rem < n2 * 128:
                                continue
                            p2 = 64
                            a2_den = n2 + (0 if share_b2 else 4)
                            p2_cost = n2 * p2 + (0 if share_b2 else p2 * pop_b)
                            rem_a2 = rem - p2_cost
                            if rem_a2 < a2_den * 64:
                                continue
                            a2 = min(a1, (rem_a2 // max(1, a2_den) // 64) * 64)
                            if a2 < 64:
                                continue
                            used = base + p2_cost + a2_den * a2
                            if used > model_cap:
                                continue
                            c1t, c2t = a1 + p1, a2 + p2
                            ratio = float(c1t) / float(c2t)
                            sc = (
                                float(used)
                                - abs(ratio - target_ratio) * 5000.0
                                + (3000.0 if c2t == 192 else 0.0)
                                + (2500.0 if p0 in (512, 640) else 0.0)
                            )
                            if sc > best_sc:
                                best_sc = sc
                                ca, cp = [a0, a1, a2], [p0, p1, p2]

    for i in range(n_bands):
        assert ca[i] >= 0 and (ca[i] == 0 or ca[i] % 64 == 0), f"C_and[{i}] must be 0 or mult of 64 (got {ca})"
        assert cp[i] >= 0 and (cp[i] == 0 or cp[i] % 32 == 0), f"C_pop[{i}] must be 0 or mult of 32 (got {cp})"
        assert ca[i] + cp[i] > 0, f"Band {i} must have C_and + C_pop > 0"
    if n_bands >= 2:
        assert ca[1] <= ca[0] and cp[1] <= cp[0], f"Band 1 shares prefix from band 0: ca={ca} cp={cp}"
    if n_bands == 3 and share_b2:
        assert ca[2] <= ca[0] and cp[2] <= cp[0], f"Band 2 shares prefix from band 0: ca={ca} cp={cp}"
    assert _w_bytes(ca, cp) <= model_cap, f"v334 config ca={ca} cp={cp} exceeds budget: {_w_bytes(ca, cp)} > {model_cap}"

    c_tots = [ca[i] + cp[i] for i in range(n_bands)]
    sws = [_v33_band_hyper(ct)[1] for ct in c_tots]
    if w_rsh_override:
        wrs = [int(x.strip()) for x in w_rsh_override.split(",") if x.strip()]
        assert len(wrs) == n_bands, f"Expected {n_bands} w_rsh values, got {wrs}"
    else:
        wrs = ([1, 0, 0] if V <= 512 else [2, 1, 0])[:n_bands]

    nested_a = ([ca[2], ca[1], ca[0]] if (n_bands == 3 and share_b2) else [ca[1], ca[0]]) if n_bands >= 2 else [ca[0]]
    nested_p = ([cp[2], cp[1], cp[0]] if (n_bands == 3 and share_b2) else [cp[1], cp[0]]) if n_bands >= 2 else [cp[0]]

    cfgs: list[dict[str, Any]] = [
        dict(
            C_and=ca[0], C_pop=cp[0], pop_nw=pop_nw, pop_mode=(pop_mode if cp[0] > 0 else 0),
            pop_z_q2=pop_z, pop_t_inc=pop_t_inc,
            pool=(safe_b5_nested_multi_v334(nested_a, xor_ctx=xor_ctx) if ca[0] > 0 else None),
            pop_slot=(pop_slot_nested_multi(nested_p, pop_nw=pop_nw, xor_ctx=xor_ctx) if cp[0] > 0 else None),
            w_rsh=wrs[0], step_w=sws[0],
        )
    ]
    if n_bands >= 2:
        cfgs.append(dict(
            C_and=ca[1], C_pop=cp[1], pop_nw=pop_nw, pop_mode=(pop_mode if cp[1] > 0 else 0),
            pop_z_q2=pop_z, pop_t_inc=pop_t_inc,
            share_from=0, share_ta_cred=1, w_rsh=wrs[1], step_w=sws[1],
        ))
    if n_bands == 3:
        if share_b2:
            cfgs.append(dict(
                C_and=ca[2], C_pop=cp[2], pop_nw=pop_nw, pop_mode=(pop_mode if cp[2] > 0 else 0),
                pop_z_q2=pop_z, pop_t_inc=pop_t_inc,
                share_from=0, share_ta_cred=0, w_rsh=wrs[2], step_w=sws[2],
            ))
        else:
            cfgs.append(dict(
                C_and=ca[2], C_pop=cp[2], pop_nw=pop_nw, pop_mode=(pop_mode if cp[2] > 0 else 0),
                pop_z_q2=pop_z, pop_t_inc=pop_t_inc,
                pool=(safe_b5_pool_v334(ca[2], xor_ctx=xor_ctx) if ca[2] > 0 else None),
                pop_slot=(pop_slot_pool(cp[2], pop_nw=pop_nw, xor_ctx=xor_ctx) if cp[2] > 0 else None),
                w_rsh=wrs[2], step_w=sws[2],
            ))

    has_and = any(x > 0 for x in ca)
    has_pop = any(x > 0 for x in cp)
    c_str = "_".join(str(x) for x in c_tots)
    if has_and and not has_pop:
        pname = f"and_{c_str}_x{xor_ctx}"
    elif has_pop and not has_and:
        pname = f"pop_{c_str}_w{pop_nw}m{pop_mode}x{xor_ctx}"
    else:
        pname = f"hyb_{c_str}_w{pop_nw}m{pop_mode}x{xor_ctx}"
    return cuts, cfgs, pname


def format_v334_accounting(m: Any, V: int, tree: dict[str, Any], aux: dict[str, Any], bpe_b: int) -> dict[str, int]:
    nn = int(tree["n_nodes"])
    MD = int(tree["MD"])
    core = m.footprint_bytes(tok_c64_nbytes=V * 8)
    extra_aux = _v33_extra_aux_bytes(V, aux)
    strict_total = core + extra_aux + bpe_b
    derived_ram = V * 4 * 2 + nn + nn * 4 + V + V * MD * 4 + V * MD
    state_ram = 4096 * (2 + 8 + 2) + nn * 4 + 256
    return {
        "core_model_bytes": int(core),
        "extra_aux_bytes": int(extra_aux),
        "bpe_bytes": int(bpe_b),
        "strict_total_bytes": int(strict_total),
        "derived_ram_bytes": int(derived_ram),
        "state_ram_bytes": int(state_ram),
    }


def _v34_rb(n: int, bits: int) -> int:
    if bits == 2:
        return (n + 4) // 5
    if bits == 4:
        return (n + 1) // 2
    return n


def _v34_est_bytes(
    V: int, nc: int, nf: int, MD: int, L: int, H: int, F: int, head_mask: int,
    w_bits: int = 8, head_bits: int = 8, wc_per_layer: int = 0,
) -> int:
    nn = V - 1
    Dc = L * H
    Df = F * H
    if w_bits <= 4:
        rb_e = (H + 1) // 2
        rb_w = _v34_rb(H, w_bits)
        b_emb = V * (rb_e + 1)
        b_cell = 2 * L * H * (rb_w + 1) + 5 * L * H
    else:
        b_emb = V * H
        b_cell = 2 * L * H * H + 5 * L * H
    if head_bits <= 4:
        if wc_per_layer:
            rb_hh = _v34_rb(H, head_bits)
            b_c = nc * (L * (rb_hh + 1) + 2)
            b_f = nf * (F * (rb_hh + 1) + 2)
        else:
            b_c = nc * (_v34_rb(Dc, head_bits) + 1 + 2)
            b_f = nf * (_v34_rb(Df, head_bits) + 1 + 2)
    else:
        b_c = nc * (Dc + 2)
        b_f = nf * (Df + 2)
    b = b_emb + b_cell + b_c + b_f + nn * 4 + (513 * 2 + 513)
    if head_mask != 0:
        if head_mask & 4:
            b += V * 8
        b += 5 * MD * 2
        if head_mask & 8:
            b += nn
    return int(b)


def pick_v34_config(
    V: int,
    tree: dict[str, Any],
    bpe_bytes: int,
    max_bytes: int,
    budget_mode: str,
    head_mask: int,
    coarse_cut: int,
    layers_ov: int,
    hidden_ov: int,
    fine_ov: int,
    fine_l0: int,
    w_bits: int = 8,
    head_bits: int = 8,
    wc_per_layer: int = 0,
) -> tuple[int, int, int, int]:
    """Pick `(L, H, F, fine_l0)` (H multiple of 16) fitting strictly inside `max_bytes`."""
    bs = split_tree_tiers(tree, (coarse_cut,))
    nc, nf = int(bs["n_nodes_b"][0]), int(bs["n_nodes_b"][1])
    MD = int(tree["MD"])
    overhead = bpe_bytes if budget_mode == "strict" else 0
    model_cap = max_bytes - overhead

    if layers_ov > 0 and hidden_ov > 0:
        L = layers_ov
        H = hidden_ov
        F = fine_ov if fine_ov > 0 else 1
        fl0 = (L - F) if fine_l0 < 0 else fine_l0
        est = _v34_est_bytes(
            V, nc, nf, MD, L, H, F, head_mask,
            w_bits=w_bits, head_bits=head_bits, wc_per_layer=wc_per_layer,
        )
        assert est <= model_cap, (
            f"v34 L={L} H={H} F={F} w{w_bits}h{head_bits} pl={wc_per_layer} cc={coarse_cut} needs {est} B > {model_cap} B"
        )
        return L, H, F, fl0

    # Dynamic search across (L, H, F): favor full budget use, strong recurrent core, and H%32==0 SIMD alignment
    l_opts = (layers_ov,) if layers_ov > 0 else (2, 3, 4, 5, 6)
    h_opts = (hidden_ov,) if hidden_ov > 0 else tuple(range(48, 353, 16))
    best: tuple[float, int, int, int, int] | None = None
    for L in l_opts:
        for H in h_opts:
            f_opts = (fine_ov,) if fine_ov > 0 else ((1,) if nf == 0 else tuple(range(1, min(L, 2) + 1)))
            for F in f_opts:
                if F > L:
                    continue
                est = _v34_est_bytes(
                    V, nc, nf, MD, L, H, F, head_mask,
                    w_bits=w_bits, head_bits=head_bits, wc_per_layer=wc_per_layer,
                )
                if est > model_cap:
                    continue
                fl0 = (L - F) if fine_l0 < 0 else min(fine_l0, L - F)
                cell_b = float(2 * L * H * ((_v34_rb(H, w_bits) + 1) if w_bits <= 4 else H))
                sc = (
                    float(est)
                    + 0.35 * cell_b
                    + (3000.0 if L >= 3 else 0.0)
                    + (1500.0 if (H % 32 == 0) else 0.0)
                    + (2000.0 if (nf > 0 and F == 1) else 0.0)
                )
                if best is None or sc > best[0]:
                    best = (sc, L, H, F, fl0)
    if best is None:
        raise ValueError(
            f"No v34 config fits model_cap={model_cap} B for V={V}, cc={coarse_cut}, w{w_bits}h{head_bits}"
        )
    return best[1], best[2], best[3], best[4]


def format_v33_accounting(m: V333Model, V: int, tree: dict[str, Any], aux: dict[str, Any], bpe_b: int, attn_win: int, h3_win: int) -> dict[str, int]:
    nn = int(tree["n_nodes"])
    MD = int(tree["MD"])
    core = m.footprint_bytes(tok_c64_nbytes=V * 8)
    extra_aux = _v33_extra_aux_bytes(V, aux)
    strict_total = core + extra_aux + bpe_b
    # Reconstructible from child_l/r + fixed seed at load time (0 B on disk/ROM)
    derived_ram = V * 4 * 2 + nn + nn * 4 + V + V * MD * 4 + V * MD
    # Runtime context ring & H3 subtree counts (V333Ctx upper bound)
    state_ram = 4096 * (2 + 8 + 2) + nn * 4 + 256
    del attn_win, h3_win
    return {
        "core_model_bytes": int(core),
        "extra_aux_bytes": int(extra_aux),
        "bpe_bytes": int(bpe_b),
        "strict_total_bytes": int(strict_total),
        "derived_ram_bytes": int(derived_ram),
        "state_ram_bytes": int(state_ram),
    }


def format_v34_accounting(m: Any, V: int, tree: dict[str, Any], bpe_b: int, attn_win: int, h3_win: int) -> dict[str, int]:
    nn = int(tree["n_nodes"])
    MD = int(tree["MD"])
    core = m.footprint_bytes()
    strict_total = core + bpe_b
    derived_ram = nn + nn * 4 + V + V * MD * 4 + V * MD
    rnn_state = int(m.L * m.H * (2 if getattr(m, "use_shift", 0) else 1))
    ring_state = (4096 * (2 + 8 + 2) + nn * 4) if m.head_mask != 0 else 0
    del attn_win, h3_win
    return {
        "core_model_bytes": int(core),
        "extra_aux_bytes": 0,
        "bpe_bytes": int(bpe_b),
        "strict_total_bytes": int(strict_total),
        "derived_ram_bytes": int(derived_ram),
        "rnn_state_bytes": int(rnn_state),
        "state_ram_bytes": int(rnn_state + ring_state),
    }


def _v341_row_bytes(cols: int, w_mode: int) -> int:
    if w_mode == 2:
        return (cols + 4) // 5
    if w_mode == 4:
        return (cols + 1) // 2
    return cols


def _v341_est_bytes(
    V: int, C: int, L: int, D: int, H: int,
    w_mode: int, e_mode: int, use_ogate: int, head_mask: int,
) -> int:
    rb_e = _v341_row_bytes(D, e_mode)
    rb_d = _v341_row_bytes(D, w_mode)
    rb_h = _v341_row_bytes(H, w_mode)
    n_hd = 3 if use_ogate else 2
    b_e = V * rb_e + (V if e_mode != 8 else 0) + V * 2 + V
    b_cls = C * D + C * 2
    b_w = L * (n_hd * H * rb_d + D * rb_h)
    b_s = L * (n_hd * H + D) if w_mode != 8 else 0
    b_t5 = 1215 if w_mode == 2 else 0
    b_bn = n_hd * L * H * 2 + L * H + D
    b_lut = 513 * 2 + 513 + 1025 * 2
    b_h = 0
    if head_mask != 0:
        b_h += 20
        if head_mask & 7:
            b_h += V * 8
        if head_mask & 8:
            b_h += C + V
    return int(b_e + b_cls + b_w + b_s + b_t5 + b_bn + b_lut + b_h)


def pick_v341_config(
    V: int,
    C: int,
    bpe_bytes: int,
    max_bytes: int,
    budget_mode: str,
    w_mode: int,
    e_mode: int,
    use_ogate: int,
    head_mask: int,
    layers_ov: int,
    d_ov: int,
    h_ov: int,
) -> tuple[int, int, int]:
    """Pick `(L, D, H)` fitting strictly inside `max_bytes` for v34.1."""
    overhead = bpe_bytes if budget_mode == "strict" else 0
    model_cap = max_bytes - overhead

    if layers_ov > 0 and d_ov > 0 and h_ov > 0:
        est = _v341_est_bytes(V, C, layers_ov, d_ov, h_ov, w_mode, e_mode, use_ogate, head_mask)
        assert est <= model_cap, (
            f"v341 L={layers_ov} D={d_ov} H={h_ov} wm={w_mode} em={e_mode} "
            f"needs {est} B > {model_cap} B"
        )
        return layers_ov, d_ov, h_ov

    l_opts = (layers_ov,) if layers_ov > 0 else (3, 4, 5, 6, 7)
    d_opts = (d_ov,) if d_ov > 0 else (96, 128, 160)
    h_opts = (h_ov,) if h_ov > 0 else (96, 128, 160, 192, 224, 256)
    n_hd = 3 if use_ogate else 2

    best: tuple[float, int, int, int] | None = None
    for L in l_opts:
        for D in d_opts:
            for H in h_opts:
                if H < D:
                    continue
                est = _v341_est_bytes(V, C, L, D, H, w_mode, e_mode, use_ogate, head_mask)
                if est > model_cap:
                    continue
                core_p = float(L * (n_hd + 1) * H * D)
                sc = (
                    float(est)
                    + 0.20 * core_p
                    + (16000.0 if D >= 128 else 0.0)
                    + (4000.0 if D == 128 else 0.0)
                    + (2500.0 if (D % 32 == 0 and H % 32 == 0) else 0.0)
                    + (2000.0 if 4 <= L <= 6 else 0.0)
                )
                if best is None or sc > best[0]:
                    best = (sc, L, D, H)
    if best is None:
        raise ValueError(f"No v341 config fits model_cap={model_cap} B for V={V}, wm={w_mode}, em={e_mode}")
    return best[1], best[2], best[3]


def format_v341_accounting(m: Any, bpe_b: int) -> dict[str, int]:
    core = m.footprint_bytes()
    strict_total = core + bpe_b
    # Reconstructed at load time from tok_cls + constant gin_8=64 (0 B unpacked weights!)
    derived_ram = int(m.V + m.V * 2 + m.L * m.D)
    rnn_state = int(m.L * m.H + (m.L * m.D if m.use_shift else 0))
    ring_state = 0
    if m.head_mask & 7:
        ring_state += 4096 * (2 + 8)
    if m.head_mask & 8:
        ring_state += 4096 * 2 + (m.C + m.V) * 2
    return {
        "core_model_bytes": int(core),
        "extra_aux_bytes": 0,
        "bpe_bytes": int(bpe_b),
        "strict_total_bytes": int(strict_total),
        "derived_ram_bytes": int(derived_ram),
        "rnn_state_bytes": int(rnn_state),
        "state_ram_bytes": int(rnn_state + ring_state),
    }


def _v33_payload(m: V333Model) -> dict[str, np.ndarray]:
    m.sync_eval()
    payload: dict[str, np.ndarray] = {
        "cuts": np.array(m.cuts, dtype=np.int32),
        "head_mask": np.array(m.head_mask, dtype=np.int32),
        "wh8": m.wh8.copy(),
        "wc8": m.wc8.copy(),
        "node_p1_q8": m.bs["node_p1_q8"].copy(),
        "band_C": np.array([h.C for h in m.holders], dtype=np.int32),
        "band_share": np.array([h.share_from for h in m.holders], dtype=np.int32),
        "band_wr": np.array([h.s.w_rsh for h in m.holders], dtype=np.int32),
    }
    for bi, h in enumerate(m.holders):
        payload[f"W8_{bi}"] = h.W_8.copy()
        payload[f"b8_{bi}"] = h.b8.copy()
        if h.share_from < 0:
            payload[f"lit0_{bi}"] = h.lit0.copy()
            payload[f"lit1_{bi}"] = h.lit1.copy()
    return payload


def _bpb_to_ppl(bpb: float, bytes_per_tok: float) -> float:
    val = bpb * bytes_per_tok
    if val > 50.0:
        return float("inf")
    return float(2.0 ** val)


# -------------------------------------------------------------------------
# 4. Rollout Audit & Story Generation
# -------------------------------------------------------------------------

def run_rollouts(
    m: Any,
    backend: str,
    label: str,
    bpe: FastWordBoundaryBPE,
    aux: dict[str, Any],
    va_ids: np.ndarray,
    sig: np.ndarray,
    lsig: np.ndarray,
    elut: np.ndarray,
    attn_win: int,
    h2_win: int,
    h3_win: int,
    gen_len: int,
    n_heldout: int,
    lowercase: bool,
    prompts_override: list[str] | None,
    tee: _Tee,
    gen_head_mask: int = -1,
) -> dict[str, Any]:
    vocab = bpe.vocab
    eot_id = int(aux.get("eot_id", _detect_eot_id(vocab)))
    is_glue = (aux["is_content"] == 0).astype(np.uint8)
    bw_def = 8 if backend == "v341" else 16
    modes: list[tuple[str, int, int, int, int]] = [
        ("greedy", 1, bw_def, 0, gen_head_mask),
        ("greedy_nr4", 1, bw_def, 4, gen_head_mask),
        ("top4_nr4", 4, bw_def, 4, gen_head_mask),
    ]
    if backend in ("v334", "v34", "v341") and gen_head_mask < 0 and (m.head_mask & 7) != 0 and (m.head_mask & 8) != 0:
        modes.append(("greedy_h3", 1, bw_def, 0, 8))

    def _gen(ps: list[np.ndarray], tk: int, bw: int, nr: int, ghm: int, sd: int) -> tuple[np.ndarray, float]:
        if backend in ("v334", "v34", "v341"):
            return m.generate_batch(
                ps, aux, sig, lsig, elut,
                gen_len=gen_len, top_k=tk, beam_w=bw, no_repeat_ngram=nr,
                attn_win=attn_win, h2_win=h2_win, h3_win=h3_win, h3_scale=64,
                seed=sd, gen_head_mask=ghm,
            )
        return m.generate_batch(
            ps, aux, sig, lsig, elut,
            gen_len=gen_len, top_k=tk, beam_w=bw, no_repeat_ngram=nr,
            attn_win=attn_win, h2_win=h2_win, h3_win=h3_win, h3_scale=64,
            seed=sd,
        )

    eot_hdr = f", eot_id={eot_id}" if eot_id >= 0 else ""
    tee.write(f"\n=== [Story Prompts] {label} (gen_len={gen_len}, 0 FP{eot_hdr}) ===")
    raw_prompts = prompts_override if prompts_override else list(DEFAULT_STORY_PROMPTS)
    p_arrays: list[np.ndarray] = []
    for pt in raw_prompts:
        norm = fast_normalize_text(pt, lowercase=lowercase)
        arr = np.ascontiguousarray(bpe.encode(norm), dtype=np.uint16)
        if eot_id >= 0:
            arr = np.ascontiguousarray(
                np.concatenate([np.array([eot_id], dtype=np.uint16), arr]),
                dtype=np.uint16,
            )
        elif len(arr) == 0:
            arr = np.array([bpe.char_to_id.get(" ", 0)], dtype=np.uint16)
        p_arrays.append(arr)

    for mname, tk, bw, nr, ghm in modes:
        out, us_tok = _gen(p_arrays, tk, bw, nr, ghm, 3400 + tk * 17 + nr)
        ghm_sfx = f", gen_hm={ghm}" if (backend in ("v334", "v34", "v341") and ghm >= 0) else ""
        tee.write(f"--- {mname.upper()} ({us_tok:.1f} us/tok, pure-int 0-FP{ghm_sfx}) ---")
        for pt, row in zip(raw_prompts, out):
            toks = row.tolist()
            if eot_id >= 0:
                hit_eot = eot_id in toks
                if hit_eot:
                    toks = toks[: toks.index(eot_id)]
                txt = "".join(vocab[int(t)] for t in toks)
                sfx = f" [EOT @ {len(toks)} tok]" if hit_eot else f" [cap {len(toks)} tok]"
            else:
                txt = "".join(vocab[int(t)] for t in toks)
                stop = txt.find("\n\n")
                if stop >= 0:
                    txt = txt[:stop]
                sfx = ""
            shown = txt.replace("\n", "\\n")
            tee.write(f"  Prompt: {pt!r}{sfx}")
            tee.write(f"       -> {shown!r}")

    held_stats: dict[str, Any] = {}
    if n_heldout > 0 and len(va_ids) > 200:
        if eot_id >= 0:
            cuts = np.nonzero(va_ids == eot_id)[0]
            valid = [
                int(cuts[i])
                for i in range(len(cuts) - 1)
                if int(cuts[i + 1] - cuts[i]) >= 48
            ]
            if valid:
                n_use = min(n_heldout, len(valid))
                hp = [
                    np.ascontiguousarray(va_ids[valid[(i * len(valid)) // n_use] : valid[(i * len(valid)) // n_use] + 32], dtype=np.uint16)
                    for i in range(n_use)
                ]
            else:
                hp = extract_heldout_prompts(va_ids, vocab, n_prompts=n_heldout, prompt_len=32, start_lo=0)
        else:
            hp = extract_heldout_prompts(va_ids, vocab, n_prompts=n_heldout, prompt_len=32, start_lo=0)
        tee.write(f"\n=== [Held-Out Val Rollouts] {label} ({len(hp)}x{gen_len} toks) ===")
        for mname, tk, bw, nr, ghm in modes:
            out, us_tok = _gen(hp, tk, bw, nr, ghm, 5100 + tk * 31 + nr)
            row_lists: list[list[int]] = []
            eot_hits = 0
            for row in out:
                tl = row.tolist()
                if eot_id >= 0 and eot_id in tl:
                    eot_hits += 1
                    cut = tl.index(eot_id)
                    tl = tl[:cut] if cut > 0 else tl[:1]
                row_lists.append(tl)
            ms = [score_rollout_metrics(p, tl, vocab, None, is_glue) for p, tl in zip(hp, row_lists)]
            qb = 100.0 * sum(x["quote_bal"] for x in ms) / len(ms)
            hq = sum(x["has_quote"] for x in ms)
            tr = 100.0 * sum(x["topic_ret_tok"] for x in ms) / len(ms)
            lr = 100.0 * sum(x["loop_4g_rate"] for x in ms) / len(ms)
            zl = 100.0 * sum(x["zero_4g_loop"] for x in ms) / len(ms)
            se = 100.0 * sum(x["sent_end"] for x in ms) / len(ms)
            avg_len = sum(len(tl) for tl in row_lists) / max(1, len(row_lists))
            held_stats[mname] = {
                "quote_bal_pct": round(qb, 1),
                "has_quote": int(hq),
                "topic_ret_pct": round(tr, 1),
                "loop_4g_pct": round(lr, 1),
                "zero_loop_pct": round(zl, 1),
                "sent_end_pct": round(se, 1),
                "us_tok": round(us_tok, 1),
            }
            if eot_id >= 0:
                held_stats[mname]["avg_len"] = round(avg_len, 1)
                held_stats[mname]["eot_hits"] = int(eot_hits)
            eot_stat = f" | AvgLen={avg_len:5.1f} EOT={eot_hits}/{len(ms)}" if eot_id >= 0 else ""
            tee.write(
                f"  [{mname:10s}] QuoteBal={qb:5.1f}% (hasQ={hq:2d}/{len(ms)}) | "
                f"TopicRet={tr:5.1f}% | 4g-Loop={lr:5.1f}% (ZeroLoop={zl:5.1f}%) | "
                f"SentEnd={se:5.1f}%{eot_stat} | {us_tok:5.1f} us/tok"
            )
    return held_stats


# -------------------------------------------------------------------------
# 5. Train + Final Evaluation Runners (`v33`, `v334`, `v34`, and `v341`)
# -------------------------------------------------------------------------

def _eval_and_report_final(
    backend: str,
    ckpt_path: Path,
    acct: dict[str, int],
    data: dict[str, Any],
    doc_reset: bool,
    attn_win: int,
    h2_win: int,
    h3_win: int,
    tr_sec: float,
    tot_tok_steps: int,
    best_nat64_seen: float,
    final_nat64_seen: float,
    best_step_toks: int,
    args: argparse.Namespace,
    sig: np.ndarray,
    lsig: np.ndarray,
    elut: np.ndarray,
    tee: _Tee,
) -> dict[str, Any]:
    _, bpe2, _, aux2, m2, meta2 = load_cp1_bundle(ckpt_path)
    nl_id = int(aux2["nl_id"])
    eot_id = int(aux2.get("eot_id", _detect_eot_id(bpe2.vocab)))
    va_ids = data["va_ids"]
    va_bytes = int(data["va_bytes"])
    va_rst = _make_reset_mask(va_ids, nl_id, doc_reset, eot_id=eot_id)

    ev_full = m2.eval_stream(
        va_ids, va_rst, va_bytes, aux2,
        attn_win=attn_win, h2_win=h2_win, h3_win=h3_win, h3_scale=64, bench_standalone=True,
    )
    if not math.isnan(best_nat64_seen):
        diff_bpb = abs(float(ev_full["bpb_nat64"]) - float(best_nat64_seen))
        assert diff_bpb <= 1e-4, (
            f"Reloaded {backend} checkpoint mismatch: {ev_full['bpb_nat64']:.6f} vs "
            f"best_nat64={best_nat64_seen:.6f} (diff={diff_bpb:.6f})"
        )
    bpt_va = float(va_bytes) / float(max(1, len(va_ids) - 1))
    ppl_nat = _bpb_to_ppl(ev_full["bpb_nat64"], bpt_va)

    v100_ids, v100_b = _prefix_for_bytes(va_ids, bpe2, 100_000)
    ev_100 = m2.eval_stream(
        v100_ids, _make_reset_mask(v100_ids, nl_id, doc_reset, eot_id=eot_id), v100_b, aux2,
        attn_win=attn_win, h2_win=h2_win, h3_win=h3_win, h3_scale=64, bench_standalone=False,
    )
    v12_ids, v12_b = _prefix_for_bytes(va_ids, bpe2, 12_000)
    ev_12 = m2.eval_stream(
        v12_ids, _make_reset_mask(v12_ids, nl_id, doc_reset, eot_id=eot_id), v12_b, aux2,
        attn_win=attn_win, h2_win=h2_win, h3_win=h3_win, h3_scale=64, bench_standalone=False,
    )

    if backend in ("v33", "v334"):
        spd_break = f"ctx={ev_full['us_ctx']:.1f} cl={ev_full['us_cl']:.1f} wk={ev_full['us_wk']:.1f} ps={ev_full['us_ps']:.1f}"
    elif backend == "v341":
        spd_break = f"rnn={ev_full['us_rnn']:.1f} attn={ev_full['us_attn']:.1f} head={ev_full['us_tree']:.1f}"
    else:
        spd_break = f"rnn={ev_full['us_rnn']:.1f} attn={ev_full['us_attn']:.1f} tree={ev_full['us_tree']:.1f}"

    split_lbl = (
        f"cls={ev_full['bpb_d07']:.4f}+tok={ev_full['bpb_d8p']:.4f}"
        if backend == "v341"
        else f"d07={ev_full['bpb_d07']:.4f}+d8p={ev_full['bpb_d8p']:.4f}"
    )
    label = f"{backend} {meta2['preset']} (V={meta2['vocab_size']}, {acct['strict_total_bytes']/1024:.1f} KiB)"
    tee.write(f"\n--- [Final Reloaded Best-Val Eval] {label} ---")
    tee.write(
        f"  Val-Full ({va_bytes:,} B, {len(va_ids)-1:,} tgts, {bpt_va:.3f} B/tok): "
        f"BPB_nat64={ev_full['bpb_nat64']:.4f} | BPB_cal={ev_full['bpb_cal']:.4f} (tau={ev_full['best_tau']:.0f}) | "
        f"{split_lbl} | PPL={ppl_nat:.2f} | T1={ev_full['t1']:.2f}%"
    )
    tee.write(
        f"  Val-100K ({v100_b:,} B): BPB_nat64={ev_100['bpb_nat64']:.4f} (cal={ev_100['bpb_cal']:.4f}, T1={ev_100['t1']:.2f}%) | "
        f"Val-12K ({v12_b:,} B): BPB_nat64={ev_12['bpb_nat64']:.4f} (cal={ev_12['bpb_cal']:.4f}, T1={ev_12['t1']:.2f}%)"
    )
    tee.write(
        f"  Decode (1c greedy, 0 FP): {ev_full['us_sa']:.2f} us/tok ({spd_break}) | "
        f"Gates: {m2.gate_summary()}"
    )
    if not math.isnan(best_nat64_seen):
        tee.write(
            f"  Selection: best_nat64={best_nat64_seen:.4f} @ {best_step_toks/1e6:.2f}M tok-steps "
            f"(final_nat64={final_nat64_seen:.4f}, reload_parity=OK) | Saved: {ckpt_path} ({ckpt_path.stat().st_size/1024:.1f} KiB .npz)"
        )
    else:
        tee.write(f"  Loaded: {ckpt_path} ({ckpt_path.stat().st_size/1024:.1f} KiB .npz)")

    # Ablations on Val-100K (mask bit 8 to truly disable H3 in v33.3/v33.4 where h3_win=0 is unbounded)
    abl: dict[str, Any] = {}
    if not args.skip_ablations and m2.head_mask != 0:
        saved_hm = m2.head_mask
        v100_rst = _make_reset_mask(v100_ids, nl_id, doc_reset, eot_id=eot_id)
        if backend == "v341":
            parts_abl: list[str] = []
            if (saved_hm & 7) != 0 and (saved_hm & 8) != 0:
                m2.head_mask = 8
                ev_h3 = m2.eval_stream(
                    v100_ids, v100_rst, v100_b, aux2,
                    attn_win=0, h2_win=0, h3_win=h3_win, h3_scale=64, bench_standalone=True,
                )
                abl["h3_only_nat64"] = round(ev_h3["bpb_nat64"], 4)
                abl["h3_only_t1"] = round(ev_h3["t1"], 2)
                abl["h3_only_us"] = round(ev_h3["us_sa"], 2)
                parts_abl.append(
                    f"H3-only (hm=8): nat64={ev_h3['bpb_nat64']:.4f} "
                    f"(T1={ev_h3['t1']:.2f}%, {ev_h3['us_sa']:.2f} us/tok)"
                )
            m2.head_mask = 0
            ev_noh = m2.eval_stream(
                v100_ids, v100_rst, v100_b, aux2,
                attn_win=0, h2_win=0, h3_win=0, h3_scale=64, bench_standalone=True,
            )
            m2.head_mask = saved_hm
            abl["no_heads_nat64"] = round(ev_noh["bpb_nat64"], 4)
            abl["no_heads_t1"] = round(ev_noh["t1"], 2)
            abl["no_heads_us"] = round(ev_noh["us_sa"], 2)
            parts_abl.append(
                f"Backbone-only (hm=0): nat64={ev_noh['bpb_nat64']:.4f} "
                f"(T1={ev_noh['t1']:.2f}%, {ev_noh['us_sa']:.2f} us/tok)"
            )
            tee.write("  [Ablation Val-100K] " + " | ".join(parts_abl))
        else:
            m2.head_mask = (saved_hm & ~8) if saved_hm > 0 else saved_hm
            ev_w256 = m2.eval_stream(
                v100_ids, v100_rst, v100_b, aux2,
                attn_win=256, h2_win=128, h3_win=0, h3_scale=64, bench_standalone=True,
            )
            ev_h3 = None
            if backend == "v34" and (saved_hm & 7) != 0 and (saved_hm & 8) != 0:
                m2.head_mask = 8
                ev_h3 = m2.eval_stream(
                    v100_ids, v100_rst, v100_b, aux2,
                    attn_win=0, h2_win=0, h3_win=h3_win, h3_scale=64, bench_standalone=True,
                )
            m2.head_mask = 0
            ev_noh = m2.eval_stream(
                v100_ids, v100_rst, v100_b, aux2,
                attn_win=0, h2_win=0, h3_win=0, h3_scale=64, bench_standalone=True,
            )
            m2.head_mask = saved_hm
            abl = {
                "w256_noh3_nat64": round(ev_w256["bpb_nat64"], 4),
                "w256_noh3_t1": round(ev_w256["t1"], 2),
                "w256_noh3_us": round(ev_w256["us_sa"], 2),
                "no_heads_nat64": round(ev_noh["bpb_nat64"], 4),
                "no_heads_t1": round(ev_noh["t1"], 2),
                "no_heads_us": round(ev_noh["us_sa"], 2),
            }
            h3_part = ""
            if ev_h3 is not None:
                abl["h3_only_nat64"] = round(ev_h3["bpb_nat64"], 4)
                abl["h3_only_t1"] = round(ev_h3["t1"], 2)
                abl["h3_only_us"] = round(ev_h3["us_sa"], 2)
                h3_part = (
                    f"H3-only (hm=8): nat64={ev_h3['bpb_nat64']:.4f} "
                    f"(T1={ev_h3['t1']:.2f}%, {ev_h3['us_sa']:.2f} us/tok) | "
                )
            tee.write(
                f"  [Ablation Val-100K] W=256 noH3: nat64={ev_w256['bpb_nat64']:.4f} "
                f"(T1={ev_w256['t1']:.2f}%, {ev_w256['us_sa']:.2f} us/tok) | "
                f"{h3_part}"
                f"Backbone-only (hm=0): nat64={ev_noh['bpb_nat64']:.4f} "
                f"(T1={ev_noh['t1']:.2f}%, {ev_noh['us_sa']:.2f} us/tok)"
            )

    held_stats = {}
    if not args.skip_rollouts:
        if backend == "v334":
            ghm_val = int(getattr(args, "v334_gen_head_mask", -1))
        elif backend == "v34":
            ghm_val = int(getattr(args, "v34_gen_head_mask", -1))
        else:
            ghm_val = int(getattr(args, "v341_gen_head_mask", -1))
        held_stats = run_rollouts(
            m2, backend, label, bpe2, aux2, va_ids, sig, lsig, elut,
            attn_win=attn_win, h2_win=h2_win, h3_win=h3_win,
            gen_len=args.gen_len, n_heldout=args.n_heldout_prompts,
            lowercase=(args.case == "lower"), prompts_override=None, tee=tee,
            gen_head_mask=ghm_val,
        )

    return {
        "backend": backend,
        "preset": meta2["preset"],
        "vocab_size": int(meta2["vocab_size"]),
        "source": data["source"],
        "train_tokens": int(len(data["tr_ids"])),
        "epochs": int(meta2["epochs"]),
        "total_tok_steps": int(tot_tok_steps),
        "train_sec": round(tr_sec, 2),
        "train_tok_s": round(tot_tok_steps / max(tr_sec, 1e-9), 1),
        "accounting": acct,
        "val_full_bytes": va_bytes,
        "val_bytes_per_tok": round(bpt_va, 4),
        "val_full_nat64": round(ev_full["bpb_nat64"], 4),
        "val_full_cal": round(ev_full["bpb_cal"], 4),
        "val_full_tau": float(ev_full["best_tau"]),
        "val_full_d07": round(ev_full["bpb_d07"], 4),
        "val_full_d8p": round(ev_full["bpb_d8p"], 4),
        "val_full_ppl": round(ppl_nat, 3),
        "val_full_t1": round(ev_full["t1"], 2),
        "val_100k_nat64": round(ev_100["bpb_nat64"], 4),
        "val_100k_t1": round(ev_100["t1"], 2),
        "val_12k_nat64": round(ev_12["bpb_nat64"], 4),
        "val_12k_t1": round(ev_12["t1"], 2),
        "final_shard_nat64": (None if math.isnan(final_nat64_seen) else round(final_nat64_seen, 4)),
        "best_step_toks": int(best_step_toks),
        "decode_us_tok_1c": round(ev_full["us_sa"], 2),
        "ablations_100k": abl,
        "rollouts": held_stats,
        "ckpt": str(ckpt_path),
    }


def train_v33(
    data: dict[str, Any],
    args: argparse.Namespace,
    sig: np.ndarray,
    lsig: np.ndarray,
    elut: np.ndarray,
    tee: _Tee,
) -> dict[str, Any]:
    bpe, tree, aux = data["bpe"], data["tree"], data["aux"]
    tr_ids, va_ids = data["tr_ids"], data["va_ids"]
    va_bytes = int(data["va_bytes"])
    V = len(bpe.vocab)
    bpe_b = bpe_serialized_bytes(bpe)
    nl_id = int(aux["nl_id"])
    eot_id = int(aux.get("eot_id", _detect_eot_id(bpe.vocab)))
    doc_reset = not args.no_doc_reset
    va_rst = _make_reset_mask(va_ids, nl_id, doc_reset, eot_id=eot_id)

    lib = load_v333_kernel()
    max_t = int(lib.v333_omp_max_threads_c())
    T = args.threads if args.threads > 0 else max(1, min(max_t, 16))
    sw_mult = args.sw_mult if args.sw_mult > 0 else (2.0 if T >= 4 else 1.0)

    cuts, cfgs, pname = pick_v33_config(
        V, tree, aux, bpe_b, args.max_bytes, args.budget_mode,
        args.head_mask, args.v33_share_b2, args.v33_clauses,
        w_rsh_override=args.v33_w_rsh,
    )
    cfgs = [dict(c) for c in cfgs]
    for c in cfgs:
        c["step_w"] = int(round(c["step_w"] * sw_mult))
        c["step_b"] = int(round(c.get("step_b", 32) * (1.5 if T >= 4 else 1.0)))

    m = V333Model(lib, tree, cuts, cfgs, head_mask=args.head_mask, seed=args.seed)
    acct = format_v33_accounting(m, V, tree, aux, bpe_b, args.attn_win, args.h3_win)
    checked = acct["strict_total_bytes"] if args.budget_mode == "strict" else acct["core_model_bytes"]
    assert checked <= args.max_bytes, f"v33 exceeded budget: {checked} > {args.max_bytes}"

    band_desc = ", ".join(
        f"b{i}:n={h.n_nodes} C={h.C}{'s' if h.share_from >= 0 else ''} rsh={h.s.w_rsh}"
        for i, h in enumerate(m.holders)
    )
    tee.write("\n" + "=" * 100)
    tee.write(
        f"[v33 Pure-Tsetlin] preset={pname} | V={V} | cuts={cuts} ({band_desc}) | "
        f"shuf={int(args.shuffle_stories)} | T={T}/{max_t} | mm={args.v33_merge_mode} | sw_mult={sw_mult:g} | warm={args.ta_warm_toks:,} | "
        f"hm={args.head_mask} | W={args.attn_win}/{args.h2_win} H3={args.h3_win}"
    )
    tee.write(
        f"  Footprint: core={acct['core_model_bytes']:,} B + aux={acct['extra_aux_bytes']:,} B + "
        f"BPE={acct['bpe_bytes']:,} B = {acct['strict_total_bytes']:,} B "
        f"({acct['strict_total_bytes']/1024:.2f} KiB <= {args.max_bytes/1024:.2f} KiB, mode={args.budget_mode}) | "
        f"derived_RAM={acct['derived_ram_bytes']/1024:.1f} KiB | state_RAM={acct['state_ram_bytes']/1024:.1f} KiB"
    )
    tee.write("=" * 100)

    epochs = args.v33_epochs if args.v33_epochs > 0 else args.epochs
    shard_sz = max(65_536, args.shard_tokens)
    n_sh = max(1, (len(tr_ids) + shard_sz - 1) // shard_sz)
    tot_shards = epochs * n_sh
    peak_sw = list(m.base_sw)
    peak_sb = list(m.base_sb)
    peak_sc = int(round(48 * (1.5 if T >= 4 else 1.0)))
    bpt_va = float(va_bytes) / float(max(1, len(va_ids) - 1))

    tag_sfx = f"_{args.tag}" if args.tag else ""
    ckpt_path = Path(args.ckpt_dir) / f"ts300k_v33_{pname}_hm{args.head_mask}_v{V}_{args.case}{tag_sfx}.npz"
    best_nat = float("inf")
    final_nat = float("inf")
    best_toks = 0
    done_toks = 0
    tr_sec = 0.0
    g_sh = 0

    for ep in range(epochs):
        ep_ids = _shuffle_story_stream(tr_ids, nl_id, args.seed + ep * 997, eot_id=eot_id) if args.shuffle_stories else tr_ids
        for si in range(n_sh):
            s0 = si * shard_sz
            s1 = min(len(ep_ids), s0 + shard_sz)
            if s1 - s0 < 4:
                continue
            seg = np.ascontiguousarray(ep_ids[s0:s1], dtype=np.uint16)
            rst = _make_reset_mask(seg, nl_id, doc_reset, eot_id=eot_id)
            fac = cosine_factor(g_sh, tot_shards, min_ratio=0.25)
            m.base_sw = [max(4, int(round(v * fac))) for v in peak_sw]
            m.base_sb = [max(4, int(round(v * fac))) for v in peak_sb]
            sc = max(4, int(round(peak_sc * fac)))

            is_first = (g_sh == 0)
            warm = min(args.ta_warm_toks, max(65_536, (len(seg) * 3) // 4)) if (is_first and T > 1) else 0
            if warm >= len(seg) - 64:
                warm = max(0, len(seg) // 2)
            # Freeze TAs after shard 0 warmup (or after ep 0 when T == 1)
            freeze_ep = 1 if (is_first or (T == 1 and ep == 0)) else 0

            ts = time.time()
            m.train_epoch(
                seg, rst, aux, sig,
                ep=0, ta_freeze_ep=freeze_ep, sw_decay=False, step_copy=sc,
                attn_win=args.attn_win, h2_win=args.h2_win, h3_win=args.h3_win, h3_scale=64,
                n_threads=T, sync_chunk=args.v33_sync_chunk, ta_warm_toks=warm, merge_mode=args.v33_merge_mode,
                seed=args.seed + ep * 313 + si * 17,
            )
            dt = time.time() - ts
            tr_sec += dt
            done_toks += len(seg) - 1
            ev = m.eval_stream(
                va_ids, va_rst, va_bytes, aux,
                attn_win=args.attn_win, h2_win=args.h2_win, h3_win=args.h3_win, h3_scale=64,
                bench_standalone=False,
            )
            nat = float(ev["bpb_nat64"])
            final_nat = nat
            mark = ""
            if nat < best_nat:
                best_nat = nat
                best_toks = done_toks
                meta = {
                    "backend": "v33", "preset": pname, "family": "ts300k",
                    "source": data["source"], "vocab_size": V, "case": args.case,
                    "train_toks": int(len(tr_ids)), "epochs": int(epochs),
                    "model_bytes": acct["core_model_bytes"],
                    "extra_aux_bytes": acct["extra_aux_bytes"],
                    "bpe_bytes": acct["bpe_bytes"],
                    "total_bytes": acct["strict_total_bytes"],
                    "val_bpb": round(nat, 4), "val_t1": round(ev["t1"], 2),
                }
                save_cp1_bundle(ckpt_path, "v33", bpe, tree, aux, _v33_payload(m), meta)
                mark = " *"
            tee.write(
                f"  ep {ep+1}/{epochs} sh {si+1}/{n_sh} ({done_toks/1e6:5.2f}M, {dt:5.1f}s, "
                f"{(len(seg)-1)/max(dt,1e-9)/1e3:6.1f}k tok/s, lr={fac:.2f}) | "
                f"Val nat64={nat:.4f} (cal={ev['bpb_cal']:.4f}, d07={ev['bpb_d07']:.4f}+d8p={ev['bpb_d8p']:.4f}) | "
                f"PPL={_bpb_to_ppl(nat, bpt_va):6.2f} | T1={ev['t1']:5.2f}%{mark}"
            )
            g_sh += 1

    return _eval_and_report_final(
        "v33", ckpt_path, acct, data, doc_reset,
        args.attn_win, args.h2_win, args.h3_win,
        tr_sec, done_toks, best_nat, final_nat, best_toks,
        args, sig, lsig, elut, tee,
    )


def train_v334(
    data: dict[str, Any],
    args: argparse.Namespace,
    sig: np.ndarray,
    lsig: np.ndarray,
    elut: np.ndarray,
    tee: _Tee,
) -> dict[str, Any]:
    from tsetlin_lm_v33_4 import V334Model, load_v334_kernel

    bpe, tree, aux = data["bpe"], data["tree"], data["aux"]
    tr_ids, va_ids = data["tr_ids"], data["va_ids"]
    va_bytes = int(data["va_bytes"])
    V = len(bpe.vocab)
    bpe_b = bpe_serialized_bytes(bpe)
    nl_id = int(aux["nl_id"])
    eot_id = int(aux.get("eot_id", _detect_eot_id(bpe.vocab)))
    doc_reset = not args.no_doc_reset
    va_rst = _make_reset_mask(va_ids, nl_id, doc_reset, eot_id=eot_id)

    lib = load_v334_kernel()
    max_t = int(lib.v334_omp_max_threads_c())
    T = args.threads if args.threads > 0 else max(1, min(max_t, 16))
    sw_mult = args.sw_mult if args.sw_mult > 0 else (2.0 if T >= 4 else 1.0)

    cuts, cfgs, pname = pick_v334_config(
        V, tree, aux, bpe_b, args.max_bytes, args.budget_mode,
        args.head_mask, args.v334_xor_ctx, args.v334_pop_nw, args.v334_pop_mode,
        args.v334_pop_z, args.v334_pop_t_inc, args.v334_share_b2,
        args.v334_and_clauses, args.v334_pop_clauses,
        w_rsh_override=args.v334_w_rsh,
    )
    cfgs = [dict(c) for c in cfgs]
    for c in cfgs:
        c["step_w"] = int(round(c["step_w"] * sw_mult))
        c["step_b"] = int(round(c.get("step_b", 32) * (1.5 if T >= 4 else 1.0)))

    m = V334Model(lib, tree, cuts, cfgs, xor_ctx=args.v334_xor_ctx, head_mask=args.head_mask, seed=args.seed)
    acct = format_v334_accounting(m, V, tree, aux, bpe_b)
    checked = acct["strict_total_bytes"] if args.budget_mode == "strict" else acct["core_model_bytes"]
    assert checked <= args.max_bytes, f"v334 exceeded budget: {checked} > {args.max_bytes}"

    band_desc = ", ".join(
        f"b{i}:n={h.n_nodes} a={h.C_and}+p={h.C_pop}{'s' if h.share_from >= 0 else ''} rsh={h.s.w_rsh}"
        for i, h in enumerate(m.holders)
    )
    tee.write("\n" + "=" * 100)
    tee.write(
        f"[v33.4 Superposition Tsetlin] preset={pname} | V={V} | cuts={cuts} ({band_desc}) | "
        f"xor={args.v334_xor_ctx} pop_nw={args.v334_pop_nw} pop_m={args.v334_pop_mode} z={args.v334_pop_z} "
        f"shuf={int(args.shuffle_stories)} | T={T}/{max_t} | mm={args.v33_merge_mode} | sw_mult={sw_mult:g} | "
        f"warm={args.ta_warm_toks:,} | hm={args.head_mask} | W={args.attn_win}/{args.h2_win} H3={args.h3_win}"
    )
    tee.write(
        f"  Footprint: core={acct['core_model_bytes']:,} B + aux={acct['extra_aux_bytes']:,} B + "
        f"BPE={acct['bpe_bytes']:,} B = {acct['strict_total_bytes']:,} B "
        f"({acct['strict_total_bytes']/1024:.2f} KiB <= {args.max_bytes/1024:.2f} KiB, mode={args.budget_mode}) | "
        f"derived_RAM={acct['derived_ram_bytes']/1024:.1f} KiB | state_RAM={acct['state_ram_bytes']/1024:.1f} KiB"
    )
    tee.write("=" * 100)

    epochs = args.v334_epochs if args.v334_epochs > 0 else args.epochs
    shard_sz = max(65_536, args.shard_tokens)
    n_sh = max(1, (len(tr_ids) + shard_sz - 1) // shard_sz)
    tot_shards = epochs * n_sh
    peak_sw = list(m.base_sw)
    peak_sb = list(m.base_sb)
    peak_sc = int(round(48 * (1.5 if T >= 4 else 1.0)))
    bpt_va = float(va_bytes) / float(max(1, len(va_ids) - 1))

    tag_sfx = f"_{args.tag}" if args.tag else ""
    ckpt_path = Path(args.ckpt_dir) / f"ts300k_v334_{pname}_hm{args.head_mask}_v{V}_{args.case}{tag_sfx}.npz"
    best_nat = float("inf")
    final_nat = float("inf")
    best_toks = 0
    done_toks = 0
    tr_sec = 0.0
    g_sh = 0

    for ep in range(epochs):
        ep_ids = _shuffle_story_stream(tr_ids, nl_id, args.seed + ep * 997, eot_id=eot_id) if args.shuffle_stories else tr_ids
        for si in range(n_sh):
            s0 = si * shard_sz
            s1 = min(len(ep_ids), s0 + shard_sz)
            if s1 - s0 < 4:
                continue
            seg = np.ascontiguousarray(ep_ids[s0:s1], dtype=np.uint16)
            rst = _make_reset_mask(seg, nl_id, doc_reset, eot_id=eot_id)
            fac = cosine_factor(g_sh, tot_shards, min_ratio=0.25)
            m.base_sw = [max(4, int(round(v * fac))) for v in peak_sw]
            m.base_sb = [max(4, int(round(v * fac))) for v in peak_sb]
            sc = max(4, int(round(peak_sc * fac)))

            is_first = (g_sh == 0)
            warm = min(args.ta_warm_toks, max(65_536, (len(seg) * 3) // 4)) if (is_first and T > 1) else 0
            if warm >= len(seg) - 64:
                warm = max(0, len(seg) // 2)
            freeze_ep = 1 if (is_first or (T == 1 and ep == 0)) else 0

            ts = time.time()
            m.train_epoch(
                seg, rst, aux, sig,
                ep=0, ta_freeze_ep=freeze_ep, sw_decay=False, step_copy=sc,
                attn_win=args.attn_win, h2_win=args.h2_win, h3_win=args.h3_win, h3_scale=64,
                n_threads=T, sync_chunk=args.v33_sync_chunk, ta_warm_toks=warm, merge_mode=args.v33_merge_mode,
                seed=args.seed + ep * 313 + si * 17,
            )
            dt = time.time() - ts
            tr_sec += dt
            done_toks += len(seg) - 1
            ev = m.eval_stream(
                va_ids, va_rst, va_bytes, aux,
                attn_win=args.attn_win, h2_win=args.h2_win, h3_win=args.h3_win, h3_scale=64,
                bench_standalone=False,
            )
            nat = float(ev["bpb_nat64"])
            final_nat = nat
            mark = ""
            if nat < best_nat:
                best_nat = nat
                best_toks = done_toks
                meta = {
                    "backend": "v334", "preset": pname, "family": "ts300k",
                    "source": data["source"], "vocab_size": V, "case": args.case,
                    "train_toks": int(len(tr_ids)), "epochs": int(epochs),
                    "model_bytes": acct["core_model_bytes"],
                    "extra_aux_bytes": acct["extra_aux_bytes"],
                    "bpe_bytes": acct["bpe_bytes"],
                    "total_bytes": acct["strict_total_bytes"],
                    "val_bpb": round(nat, 4), "val_t1": round(ev["t1"], 2),
                }
                save_cp1_bundle(ckpt_path, "v334", bpe, tree, aux, m.to_payload(), meta)
                mark = " *"
            cs_info = f" | {m.clause_summary()}" if is_first else ""
            tee.write(
                f"  ep {ep+1}/{epochs} sh {si+1}/{n_sh} ({done_toks/1e6:5.2f}M, {dt:5.1f}s, "
                f"{(len(seg)-1)/max(dt,1e-9)/1e3:6.1f}k tok/s, lr={fac:.2f}) | "
                f"Val nat64={nat:.4f} (cal={ev['bpb_cal']:.4f}, d07={ev['bpb_d07']:.4f}+d8p={ev['bpb_d8p']:.4f}) | "
                f"PPL={_bpb_to_ppl(nat, bpt_va):6.2f} | T1={ev['t1']:5.2f}%{mark}{cs_info}"
            )
            g_sh += 1

    return _eval_and_report_final(
        "v334", ckpt_path, acct, data, doc_reset,
        args.attn_win, args.h2_win, args.h3_win,
        tr_sec, done_toks, best_nat, final_nat, best_toks,
        args, sig, lsig, elut, tee,
    )


def train_v34(
    data: dict[str, Any],
    args: argparse.Namespace,
    sig: np.ndarray,
    lsig: np.ndarray,
    elut: np.ndarray,
    tee: _Tee,
) -> dict[str, Any]:
    from tsetlin_lm_v34_hybrid import SIMD_NAMES, V34HybridModel, load_v34_kernel

    bpe, tree, aux = data["bpe"], data["tree"], data["aux"]
    tr_ids, va_ids = data["tr_ids"], data["va_ids"]
    va_bytes = int(data["va_bytes"])
    V = len(bpe.vocab)
    bpe_b = bpe_serialized_bytes(bpe)
    nl_id = int(aux["nl_id"])
    eot_id = int(aux.get("eot_id", _detect_eot_id(bpe.vocab)))
    doc_reset = not args.no_doc_reset
    va_rst = _make_reset_mask(va_ids, nl_id, doc_reset, eot_id=eot_id)

    lib = load_v34_kernel()
    max_t = int(lib.v34_omp_max_threads_c())
    T = args.threads if args.threads > 0 else max(1, min(max_t, 16))
    simd_name = SIMD_NAMES.get(int(lib.v34_simd_mode_c()), "unknown")
    bc = args.v34_batch_chunks if args.v34_batch_chunks > 0 else ((max(8, T) + T - 1) // T) * T
    cc = int(args.v34_coarse_cut)

    wb = int(args.v34_w_bits)
    hb = int(args.v34_head_bits)
    use_shift = 1 if args.v34_shift else 0
    spatial_bp = 1 if args.v34_spatial_bp else 0
    use_resid = 1 if args.v34_resid else 0
    wc_per_layer = (1 if args.v34_wc_per_layer else 0) if hb <= 4 else 0

    L, H, F, fl0 = pick_v34_config(
        V, tree, bpe_b, args.max_bytes, args.budget_mode, args.head_mask,
        cc, args.v34_layers, args.v34_hidden, args.v34_fine_layers, args.v34_fine_l0,
        w_bits=wb, head_bits=hb, wc_per_layer=wc_per_layer,
    )
    if H % 16 != 0:
        tee.write(f"[Warn] v34 H={H} is not a multiple of 16; SIMD tail fallback may reduce speed.")
    m = V34HybridModel(
        lib, tree, V=V, H=H, n_layers=L, fine_layers=F, fine_l0=fl0,
        coarse_cut=cc, head_mask=args.head_mask,
        in_rsh=(args.v34_in_rsh if args.v34_in_rsh > 0 else None),
        rsh_c=(args.v34_rsh_c if args.v34_rsh_c > 0 else None),
        rsh_f=(args.v34_rsh_f if args.v34_rsh_f > 0 else None),
        init_emb=(None if args.no_svd_emb else data["emb"]),
        seed=args.seed,
        w_bits=wb,
        head_bits=hb,
        use_shift=use_shift,
        spatial_bp=spatial_bp,
        use_resid=use_resid,
        wc_per_layer=wc_per_layer,
        i4_cap_q6=args.v34_i4_cap_q6,
    )
    acct = format_v34_accounting(m, V, tree, bpe_b, args.attn_win, args.h3_win)
    checked = acct["strict_total_bytes"] if args.budget_mode == "strict" else acct["core_model_bytes"]
    assert checked <= args.max_bytes, f"v34 exceeded budget: {checked} > {args.max_bytes}"
    pname = f"mingru{L}_H{H}_f{F}_fl{fl0}_cc{cc}"
    if wb != 8 or hb != 8:
        pname += f"_w{wb}h{hb}"
    if use_shift:
        pname += "_sh"
    if spatial_bp:
        pname += "_sbp"
    if use_resid:
        pname += "_res"
    if wc_per_layer:
        pname += "_pl"
    cap_tag = f" cap={m.i4_cap_q6}" if m.i4_cap_q6 > 8128 else ""
    eot_tag = f" eot={eot_id}" if eot_id >= 0 else ""

    tee.write("\n" + "=" * 100)
    tee.write(
        f"[v34 Integer-minGRU Bridge] preset={pname} | V={V} | params={m.param_count()/1e3:.1f}k | "
        f"prec=w{wb}h{hb} sh={use_shift} sbp={spatial_bp} res={use_resid} pl={wc_per_layer}{cap_tag}{eot_tag} | simd={simd_name} | "
        f"T={T}/{max_t} | bc={bc} ({bc*args.v34_chunk_len} tok/step, cl={args.v34_chunk_len}, ov={args.v34_overlap}) | "
        f"rsh={m.in_rsh}/{m.rsh_c}/{m.rsh_f} | svd={int(not args.no_svd_emb)} shuf={int(args.shuffle_stories)} | "
        f"hm={args.head_mask} | W={args.attn_win}/{args.h2_win} H3={args.h3_win}"
    )
    tee.write(
        f"  Footprint: core={acct['core_model_bytes']:,} B + BPE={acct['bpe_bytes']:,} B = "
        f"{acct['strict_total_bytes']:,} B ({acct['strict_total_bytes']/1024:.2f} KiB <= "
        f"{args.max_bytes/1024:.2f} KiB, mode={args.budget_mode}) | "
        f"derived_RAM={acct['derived_ram_bytes']/1024:.1f} KiB (0 B unpack) | "
        f"state_RAM={acct['state_ram_bytes']/1024:.1f} KiB (rnn={acct['rnn_state_bytes']} B)"
    )
    tee.write("=" * 100)

    epochs = args.v34_epochs if args.v34_epochs > 0 else args.epochs
    shard_sz = max(65_536, args.shard_tokens)
    n_sh = max(1, (len(tr_ids) + shard_sz - 1) // shard_sz)
    tot_shards = epochs * n_sh
    bpt_va = float(va_bytes) / float(max(1, len(va_ids) - 1))

    tag_sfx = f"_{args.tag}" if args.tag else ""
    ckpt_path = Path(args.ckpt_dir) / f"ts300k_v34_{pname}_hm{args.head_mask}_v{V}_{args.case}{tag_sfx}.npz"
    train_ckpt_out = Path(args.v34_save_train_ckpt) if args.v34_save_train_ckpt else None
    best_nat = float("inf")
    final_nat = float("inf")
    best_toks = 0
    done_toks = 0
    tr_sec = 0.0
    g_sh = 0
    saved_train_ckpt = False

    if args.v34_resume_train:
        rpath = Path(args.v34_resume_train)
        rmeta = m.load_train_state_file(rpath, reset_opt=bool(args.v34_resume_reset_opt))
        ev0 = m.eval_stream(
            va_ids, va_rst, va_bytes, aux,
            attn_win=args.attn_win, h2_win=args.h2_win, h3_win=args.h3_win, h3_scale=64,
            bench_standalone=False,
        )
        best_nat = float(ev0["bpb_nat64"])
        final_nat = best_nat
        meta0 = {
            "backend": "v34", "preset": pname, "family": "ts300k",
            "source": data["source"], "vocab_size": V, "case": args.case,
            "train_toks": int(len(tr_ids)), "epochs": int(epochs),
            "model_bytes": acct["core_model_bytes"],
            "extra_aux_bytes": 0,
            "bpe_bytes": acct["bpe_bytes"],
            "total_bytes": acct["strict_total_bytes"],
            "val_bpb": round(best_nat, 4), "val_t1": round(ev0["t1"], 2),
        }
        save_cp1_bundle(ckpt_path, "v34", bpe, tree, aux, m.to_payload(), meta0)
        tee.write(
            f"  [Resume] Loaded full Q6+L1-Adam state from {rpath} (reset_opt={int(bool(args.v34_resume_reset_opt))}) | "
            f"init Val nat64={best_nat:.4f} (PPL={_bpb_to_ppl(best_nat, bpt_va):.2f}, T1={ev0['t1']:.2f}%)"
            + (f" | prev={rmeta}" if rmeta else "")
        )

    for ep in range(epochs):
        ep_ids = _shuffle_story_stream(tr_ids, nl_id, args.seed + ep * 997, eot_id=eot_id) if args.shuffle_stories else tr_ids
        for si in range(n_sh):
            s0 = si * shard_sz
            s1 = min(len(ep_ids), s0 + shard_sz)
            if s1 - s0 < 4:
                continue
            seg = np.ascontiguousarray(ep_ids[s0:s1], dtype=np.uint16)
            rst = _make_reset_mask(seg, nl_id, doc_reset, eot_id=eot_id)
            fac = cosine_factor(g_sh, tot_shards, min_ratio=args.v34_min_lr_ratio)
            sc = max(2, int(round(args.v34_step_cell * fac))) if args.v34_step_cell > 0 else 0
            se = max(2, int(round(args.v34_step_emb * fac))) if args.v34_step_emb > 0 else 0
            st_w = max(2, int(round(args.v34_step_tree * fac))) if args.v34_step_tree > 0 else 0
            shd = max(1, int(round(args.v34_step_head * fac))) if args.v34_step_head > 0 else 0
            if args.v34_wd_sh > 0 and not args.v34_no_wd_scale:
                wd_eff = args.v34_wd_sh + max(0, int(round(-math.log2(max(fac, 1e-3)))))
            else:
                wd_eff = int(args.v34_wd_sh)

            st = m.train_epoch(
                seg, rst, aux, sig, ep=0,
                chunk_len=args.v34_chunk_len, overlap=args.v34_overlap, batch_chunks=bc, n_threads=T,
                use_rtrl=1, step_cell=sc, step_emb=se, step_tree=st_w, step_head=shd,
                wd_sh=wd_eff, decay=False,
                attn_win=args.attn_win, h2_win=args.h2_win, h3_win=args.h3_win, h3_scale=64,
                seed=args.seed + ep * 313 + si * 17,
            )
            dt = float(st["sec"])
            tr_sec += dt
            done_toks += len(seg) - 1
            ev = m.eval_stream(
                va_ids, va_rst, va_bytes, aux,
                attn_win=args.attn_win, h2_win=args.h2_win, h3_win=args.h3_win, h3_scale=64,
                bench_standalone=False,
            )
            nat = float(ev["bpb_nat64"])
            final_nat = nat
            mark = ""
            if nat < best_nat:
                best_nat = nat
                best_toks = done_toks
                meta = {
                    "backend": "v34", "preset": pname, "family": "ts300k",
                    "source": data["source"], "vocab_size": V, "case": args.case,
                    "train_toks": int(len(tr_ids)), "epochs": int(epochs),
                    "model_bytes": acct["core_model_bytes"],
                    "extra_aux_bytes": 0,
                    "bpe_bytes": acct["bpe_bytes"],
                    "total_bytes": acct["strict_total_bytes"],
                    "val_bpb": round(nat, 4), "val_t1": round(ev["t1"], 2),
                    "best_toks": int(best_toks),
                }
                save_cp1_bundle(ckpt_path, "v34", bpe, tree, aux, m.to_payload(), meta)
                if train_ckpt_out is not None:
                    m.save_train_state(train_ckpt_out, meta_json=json.dumps(meta))
                    saved_train_ckpt = True
                mark = " *"
            tee.write(
                f"  ep {ep+1}/{epochs} sh {si+1}/{n_sh} ({done_toks/1e6:5.2f}M, {dt:5.1f}s, "
                f"{st['tok_s']/1e3:6.1f}k tok/s, lr={fac:.2f} [{sc}/{se}/{st_w}/{shd}] wd={wd_eff}) | "
                f"Val nat64={nat:.4f} (cal={ev['bpb_cal']:.4f}, d07={ev['bpb_d07']:.4f}+d8p={ev['bpb_d8p']:.4f}) | "
                f"PPL={_bpb_to_ppl(nat, bpt_va):6.2f} | T1={ev['t1']:5.2f}%{mark}"
            )
            g_sh += 1

    if train_ckpt_out is not None:
        if not saved_train_ckpt and not train_ckpt_out.exists():
            m.save_train_state(train_ckpt_out, meta_json=json.dumps({"preset": pname, "val_bpb": round(final_nat, 4)}))
        if train_ckpt_out.exists():
            tee.write(f"  [Train State] Best Q6+L1-Adam checkpoint: {train_ckpt_out} ({train_ckpt_out.stat().st_size / (1024*1024):.2f} MiB)")

    return _eval_and_report_final(
        "v34", ckpt_path, acct, data, doc_reset,
        args.attn_win, args.h2_win, args.h3_win,
        tr_sec, done_toks, best_nat, final_nat, best_toks,
        args, sig, lsig, elut, tee,
    )


def train_v341(
    data: dict[str, Any],
    args: argparse.Namespace,
    sig: np.ndarray,
    lsig: np.ndarray,
    elut: np.ndarray,
    tee: _Tee,
) -> dict[str, Any]:
    from tsetlin_lm_v34_hybrid import SIMD_NAMES
    from tsetlin_lm_v34_1 import (
        V341Model,
        build_semantic_clusters,
        default_v341_clusters,
        load_v341_kernel,
        w_mode_tag,
    )

    bpe, tree, aux = data["bpe"], data["tree"], data["aux"]
    tr_ids, va_ids = data["tr_ids"], data["va_ids"]
    va_bytes = int(data["va_bytes"])
    V = len(bpe.vocab)
    bpe_b = bpe_serialized_bytes(bpe)
    nl_id = int(aux["nl_id"])
    eot_id = int(aux.get("eot_id", _detect_eot_id(bpe.vocab)))
    doc_reset = not args.no_doc_reset
    va_rst = _make_reset_mask(va_ids, nl_id, doc_reset, eot_id=eot_id)

    lib = load_v341_kernel()
    max_t = int(lib.v341_omp_max_threads_c())
    T = args.threads if args.threads > 0 else max(1, min(max_t, 16))
    simd_name = SIMD_NAMES.get(int(lib.v341_simd_mode_c()), "unknown")
    bc = args.v34_batch_chunks if args.v34_batch_chunks > 0 else ((max(8, T) + T - 1) // T) * T

    C = int(args.v341_clusters) if args.v341_clusters > 0 else default_v341_clusters(V)
    wm = int(args.v341_w_mode)
    em = int(args.v341_e_mode)
    use_shift = 0 if args.v341_no_shift else 1
    use_ogate = 0 if args.v341_no_ogate else 1

    L, D, H = pick_v341_config(
        V, C, bpe_b, args.max_bytes, args.budget_mode, wm, em, use_ogate, args.head_mask,
        args.v341_layers, args.v341_d_model, args.v341_hidden,
    )
    svd_n = min(len(tr_ids), args.svd_tokens)
    tr_counts = np.bincount(tr_ids[:svd_n], minlength=V)
    clusters = build_semantic_clusters(data["emb"], tr_counts, V, C)

    m = V341Model(
        lib, clusters, L=L, D=D, H=H, w_mode=wm, e_mode=em,
        use_shift=use_shift, use_ogate=use_ogate, head_mask=args.head_mask,
        in_rsh=(args.v341_in_rsh if args.v341_in_rsh > 0 else None),
        wp_rsh=(args.v341_wp_rsh if args.v341_wp_rsh > 0 else None),
        rsh_cls=(args.v341_rsh_cls if args.v341_rsh_cls > 0 else None),
        rsh_tok=(args.v341_rsh_tok if args.v341_rsh_tok > 0 else None),
        init_emb=(None if args.no_svd_emb else data["emb"]),
        seed=args.seed,
    )
    acct = format_v341_accounting(m, bpe_b)
    checked = acct["strict_total_bytes"] if args.budget_mode == "strict" else acct["core_model_bytes"]
    assert checked <= args.max_bytes, f"v341 exceeded budget: {checked} > {args.max_bytes}"
    pname = f"{w_mode_tag(wm)}e{em}_L{L}_D{D}_H{H}_C{C}"
    if not use_shift:
        pname += "_nosh"
    if not use_ogate:
        pname += "_noog"

    tee.write("\n" + "=" * 100)
    tee.write(
        f"[v34.1 Packed Gated-minGRU + Tied Cluster Head] preset={pname} | V={V} ({C}x{V//C}) | "
        f"params={m.param_count()/1e3:.1f}k | simd={simd_name} | T={T}/{max_t} | "
        f"bc={bc} ({bc*args.v34_chunk_len} tok/step, cl={args.v34_chunk_len}, ov={args.v34_overlap}) | "
        f"rsh={m.in_rsh}/{m.wp_rsh}/{m.rsh_cls}/{m.rsh_tok} | shift={use_shift} og={use_ogate} "
        f"svd={int(not args.no_svd_emb)} shuf={int(args.shuffle_stories)} | hm={args.head_mask} | W={args.attn_win}/{args.h2_win} H3={args.h3_win}"
    )
    tee.write(
        f"  Footprint: core={acct['core_model_bytes']:,} B + BPE={acct['bpe_bytes']:,} B = "
        f"{acct['strict_total_bytes']:,} B ({acct['strict_total_bytes']/1024:.2f} KiB <= "
        f"{args.max_bytes/1024:.2f} KiB, mode={args.budget_mode}) | "
        f"derived_RAM={acct['derived_ram_bytes']/1024:.1f} KiB (0 B unpack) | "
        f"state_RAM={acct['state_ram_bytes']/1024:.1f} KiB (rnn={acct['rnn_state_bytes']} B)"
    )
    tee.write("=" * 100)

    epochs = args.v341_epochs if args.v341_epochs > 0 else args.epochs
    shard_sz = max(65_536, args.shard_tokens)
    n_sh = max(1, (len(tr_ids) + shard_sz - 1) // shard_sz)
    tot_shards = epochs * n_sh
    bpt_va = float(va_bytes) / float(max(1, len(va_ids) - 1))

    tag_sfx = f"_{args.tag}" if args.tag else ""
    ckpt_path = Path(args.ckpt_dir) / f"ts300k_v341_{pname}_hm{args.head_mask}_v{V}_{args.case}{tag_sfx}.npz"
    best_nat = float("inf")
    final_nat = float("inf")
    best_toks = 0
    done_toks = 0
    tr_sec = 0.0
    g_sh = 0

    for ep in range(epochs):
        ep_ids = _shuffle_story_stream(tr_ids, nl_id, args.seed + ep * 997, eot_id=eot_id) if args.shuffle_stories else tr_ids
        for si in range(n_sh):
            s0 = si * shard_sz
            s1 = min(len(ep_ids), s0 + shard_sz)
            if s1 - s0 < 4:
                continue
            seg = np.ascontiguousarray(ep_ids[s0:s1], dtype=np.uint16)
            rst = _make_reset_mask(seg, nl_id, doc_reset, eot_id=eot_id)
            fac = cosine_factor(g_sh, tot_shards, min_ratio=args.v34_min_lr_ratio)
            sc = max(4, int(round(args.v341_step_cell * fac)))
            se = max(4, int(round(args.v341_step_emb * fac)))
            scl = max(4, int(round(args.v341_step_cls * fac)))
            shd = max(4, int(round(args.v341_step_head * fac)))
            if args.v34_wd_sh > 0 and not args.v34_no_wd_scale:
                wd_eff = args.v34_wd_sh + max(0, int(round(-math.log2(max(fac, 1e-3)))))
            else:
                wd_eff = int(args.v34_wd_sh)

            st = m.train_epoch(
                seg, rst, aux, ep=0,
                chunk_len=args.v34_chunk_len, overlap=args.v34_overlap, batch_chunks=bc, n_threads=T,
                use_rtrl=1, step_cell=sc, step_emb=se, step_cls=scl, step_head=shd,
                wd_sh=wd_eff, decay=False,
                attn_win=args.attn_win, h2_win=args.h2_win, h3_win=args.h3_win, h3_scale=64,
                seed=args.seed + ep * 313 + si * 17,
            )
            dt = float(st["sec"])
            tr_sec += dt
            done_toks += len(seg) - 1
            ev = m.eval_stream(
                va_ids, va_rst, va_bytes, aux,
                attn_win=args.attn_win, h2_win=args.h2_win, h3_win=args.h3_win, h3_scale=64,
                bench_standalone=False,
            )
            nat = float(ev["bpb_nat64"])
            final_nat = nat
            mark = ""
            if nat < best_nat:
                best_nat = nat
                best_toks = done_toks
                meta = {
                    "backend": "v341", "preset": pname, "family": "ts300k",
                    "source": data["source"], "vocab_size": V, "case": args.case,
                    "train_toks": int(len(tr_ids)), "epochs": int(epochs),
                    "model_bytes": acct["core_model_bytes"],
                    "extra_aux_bytes": 0,
                    "bpe_bytes": acct["bpe_bytes"],
                    "total_bytes": acct["strict_total_bytes"],
                    "val_bpb": round(nat, 4), "val_t1": round(ev["t1"], 2),
                }
                save_cp1_bundle(ckpt_path, "v341", bpe, tree, aux, m.to_payload(), meta)
                mark = " *"
            tee.write(
                f"  ep {ep+1}/{epochs} sh {si+1}/{n_sh} ({done_toks/1e6:5.2f}M, {dt:5.1f}s, "
                f"{st['tok_s']/1e3:6.1f}k tok/s, lr={fac:.2f} [{sc}/{se}/{scl}/{shd}] wd={wd_eff}) | "
                f"Val nat64={nat:.4f} (cal={ev['bpb_cal']:.4f}, cls={ev['bpb_d07']:.4f}+tok={ev['bpb_d8p']:.4f}) | "
                f"PPL={_bpb_to_ppl(nat, bpt_va):6.2f} | T1={ev['t1']:5.2f}%{mark}"
            )
            g_sh += 1

    return _eval_and_report_final(
        "v341", ckpt_path, acct, data, doc_reset,
        args.attn_win, args.h2_win, args.h3_win,
        tr_sec, done_toks, best_nat, final_nat, best_toks,
        args, sig, lsig, elut, tee,
    )


def cmd_generate(args: argparse.Namespace) -> None:
    if not args.ckpt:
        raise ValueError("--ckpt is required for --mode generate")
    sig, lsig, elut = build_sigmoid_lut_q16(), build_log_sig_lut_q9(), build_exp_lut_q16()
    backend, bpe, _, aux, m, meta = load_cp1_bundle(Path(args.ckpt))
    tee = _Tee(Path(args.out_log) if args.out_log else None, append=args.append_log)
    prompts = [p.strip() for p in args.prompts.split("||") if p.strip()] if args.prompts else None
    label = f"{backend} {meta['preset']} (V={meta['vocab_size']}, {meta['total_bytes']/1024:.1f} KiB)"
    if backend == "v334":
        ghm_val = args.v334_gen_head_mask
    elif backend == "v34":
        ghm_val = args.v34_gen_head_mask
    else:
        ghm_val = args.v341_gen_head_mask
    run_rollouts(
        m, backend, label, bpe, aux, np.zeros(0, dtype=np.uint16), sig, lsig, elut,
        attn_win=args.attn_win, h2_win=args.h2_win, h3_win=args.h3_win,
        gen_len=args.gen_len, n_heldout=0,
        lowercase=(str(meta.get("case", "mixed")) == "lower"),
        prompts_override=prompts, tee=tee,
        gen_head_mask=ghm_val,
    )


def cmd_eval(args: argparse.Namespace) -> None:
    if not args.ckpt:
        raise ValueError("--ckpt is required for --mode eval")
    sig, lsig, elut = build_sigmoid_lut_q16(), build_log_sig_lut_q9(), build_exp_lut_q16()
    ckpt_p = Path(args.ckpt)
    backend, bpe, tree, aux, m, meta = load_cp1_bundle(ckpt_p)
    V = len(bpe.vocab)
    eot_id = int(aux.get("eot_id", _detect_eot_id(bpe.vocab)))
    eot_sfx = "_eot" if eot_id >= 0 else ""
    case_tag = str(meta.get("case", args.case))
    lowercase = (case_tag == "lower")
    tee = _Tee(Path(args.out_log) if args.out_log else None, append=args.append_log)

    # Prefer matching cached validation slice for exact parity; otherwise encode val-file or HF validation
    va_ids: np.ndarray | None = None
    va_bytes = 0
    src_desc = str(meta.get("source", f"hf:roneneldan/TinyStories ({case_tag})"))
    if args.val_file is None:
        cdir = Path(args.cache_dir)
        pat = f"ts300k_*_v{V}_{case_tag}{eot_sfx}_*_vb{args.val_bytes}.meta.npz"
        hits = sorted(cdir.glob(pat)) if cdir.exists() else []
        for hp in hits:
            z = np.load(hp, allow_pickle=False)
            bpe_c = _deserialize_bpe(z)
            if bpe_c.vocab == bpe.vocab:
                va_ids = np.ascontiguousarray(z["va_ids"], dtype=np.uint16)
                va_bytes = int(z["va_bytes"])
                tee.write(f"[Eval] Reusing cached val slice from {hp.name} ({len(va_ids):,} toks, {va_bytes:,} B)")
                break
    if va_ids is None:
        va_iter = _iter_stories_file(Path(args.val_file)) if args.val_file else _iter_stories_hf("validation")
        parts: list[str] = []
        tot_b = 0
        for raw in va_iter:
            s = fast_normalize_text(raw, lowercase=lowercase).strip()
            if len(s) < 20:
                continue
            if eot_id >= 0:
                parts.append(s)
                tot_b += len(s) + 1
            else:
                blk = s + "\n\n"
                parts.append(blk)
                tot_b += len(blk)
            if tot_b >= args.val_bytes:
                break
        if eot_id >= 0:
            va_txt = "".join(EOT_CHAR + s for s in parts) + EOT_CHAR
            va_bytes = len(va_txt.encode("utf-8"))
            va_ids = _encode_stories_eot(parts, bpe, eot_id, trailing_eot=True)
        else:
            va_txt = "".join(parts)
            va_bytes = len(va_txt.encode("utf-8"))
            va_ids = np.ascontiguousarray(bpe.encode(va_txt), dtype=np.uint16)
        assert bpe.decode(va_ids) == va_txt, "Validation BPE round-trip mismatch during --mode eval!"
        tee.write(f"[Eval] Encoded val slice ({len(va_ids):,} toks, {va_bytes:,} B, lossless=OK)")

    bpe_b = bpe_serialized_bytes(bpe)
    if backend == "v33":
        acct = format_v33_accounting(m, V, tree, aux, bpe_b, args.attn_win, args.h3_win)
    elif backend == "v334":
        acct = format_v334_accounting(m, V, tree, aux, bpe_b)
    elif backend == "v341":
        acct = format_v341_accounting(m, bpe_b)
    else:
        acct = format_v34_accounting(m, V, tree, bpe_b, args.attn_win, args.h3_win)
    args.case = case_tag
    data = {"source": src_desc, "tr_ids": range(int(meta.get("train_toks", 0))), "va_ids": va_ids, "va_bytes": va_bytes}
    res = _eval_and_report_final(
        backend, ckpt_p, acct, data, not args.no_doc_reset,
        args.attn_win, args.h2_win, args.h3_win,
        0.0, 0, float("nan"), float("nan"), 0,
        args, sig, lsig, elut, tee,
    )
    if args.out_json:
        jp = Path(args.out_json)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps({"results": [res]}, indent=2) + "\n", encoding="utf-8")
        tee.write(f"[Saved JSON] {jp}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Strict <= 300 KiB TinyStories Pure-Integer Tsetlin Benchmark")
    ap.add_argument("--mode", choices=["train", "eval", "generate"], default="train")
    ap.add_argument("--backend", choices=["v33", "v334", "v34", "v341", "both", "all"], default="both",
                    help="v33 (pure Tsetlin), v334 (VSA-XOR + Signed Ternary-POPCNT), v34 (int8 minGRU-SemFreq), v341 (packed gated minGRU), both (v33+v34), or all")
    ap.add_argument("--vocab-size", type=int, choices=[256, 384, 512, 1024, 2048], default=512,
                    help="Lossless WordBoundaryBPE vocab size (default: 512)")
    ap.add_argument("--case", choices=["mixed", "lower"], default="mixed",
                    help="Text casing: mixed (default TinyStories) or lower (matches v12 251KB)")
    ap.add_argument("--max-bytes", type=int, default=CAP_300_KIB,
                    help="Hard packed footprint cap in bytes (default: 307200 = 300 KiB)")
    ap.add_argument("--budget-mode", choices=["strict", "weights_only"], default="strict",
                    help="strict bills BPE + count-derived aux inside max-bytes; weights_only excludes them")

    # Data & caching (no silent fallback)
    ap.add_argument("--train-tokens", type=int, default=10_000_000,
                    help="Number of training tokens to stream/encode (default: 10,000,000)")
    ap.add_argument("--val-bytes", type=int, default=200_000,
                    help="Minimum held-out validation bytes from official validation split (default: 200,000)")
    ap.add_argument("--bpe-sample-chars", type=int, default=3_000_000,
                    help="Train-only character prefix used to fit BPE merges (default: 3,000,000)")
    ap.add_argument("--svd-tokens", type=int, default=3_000_000,
                    help="Train-only token prefix used for PPMI-SVD and SemFreq tree (default: 3,000,000)")
    ap.add_argument("--train-file", default=None, help="Optional local UTF-8/ASCII train text file (blank-line stories)")
    ap.add_argument("--val-file", default=None, help="Optional local UTF-8/ASCII val text file (blank-line stories)")
    ap.add_argument("--cache-dir", default="/tmp/ts300k_cache", help="Directory for tokenized .u16 and tree cache")
    ap.add_argument("--rebuild-cache", action="store_true", help="Force rebuilding tokenized dataset cache")
    ap.add_argument("--use-eot", action="store_true",
                    help="Use dedicated <EOT> (0x04) story delimiter so internal blank lines never reset or truncate stories")
    ap.add_argument("--no-doc-reset", action="store_true", help="Disable state reset on story boundaries")
    ap.add_argument("--shuffle-stories", action="store_true",
                    help="Deterministically shuffle complete stories per epoch (fixes sequential corpus drift without cache rebuild)")

    # Shared training / context
    ap.add_argument("--epochs", type=int, default=1, help="Default epochs for all backends (default: 1)")
    ap.add_argument("--shard-tokens", type=int, default=2_000_000, help="Tokens per eval/decay shard (default: 2,000,000)")
    ap.add_argument("--threads", type=int, default=0, help="OpenMP threads (0 = auto, capped at 16)")
    ap.add_argument("--head-mask", type=int, default=15, help="Induction head bitmask (15 = H0-H3, 8 = H3-only, 0 = none)")
    ap.add_argument("--attn-win", type=int, default=1024, help="H0/H1 induction window (default: 1024)")
    ap.add_argument("--h2-win", type=int, default=128, help="H2 semantic-POPCNT window (default: 128)")
    ap.add_argument("--h3-win", type=int, default=1024, help="H3 Dirichlet subtree cache window (default: 1024)")
    ap.add_argument("--seed", type=int, default=3401, help="Deterministic RNG seed")
    ap.add_argument("--tag", default=None, help="Optional suffix appended to saved checkpoint filename")

    # v33 pure-Tsetlin knobs
    ap.add_argument("--v33-epochs", type=int, default=0, help="Override epoch count for v33 (0 = use --epochs)")
    ap.add_argument("--v33-clauses", default=None, help="Override v33 clause counts, e.g. 3072,832,192")
    ap.add_argument("--v33-w-rsh", default=None, help="Override v33 per-band w_rsh shifts, e.g. 4,3,2")
    ap.add_argument("--v33-share-b2", action="store_true", help="Share band-2 clause literals from band 0")
    ap.add_argument("--v33-sync-chunk", type=int, default=8192, help="OpenMP sync chunk size for v33/v334 (default: 8192)")
    ap.add_argument("--v33-merge-mode", type=int, choices=[0, 1, 2, 3], default=2,
                    help="v33/v334 OpenMP merge mode (0=FedAvg, 1=sqrt, 2=adaptive hit-scaled, 3=sum)")
    ap.add_argument("--ta-warm-toks", type=int, default=1_000_000,
                    help="Single-thread TA warmup tokens on shard 0 (default: 1,000,000)")
    ap.add_argument("--sw-mult", type=float, default=0.0, help="v33/v334 step_w multiplier (0 = auto: 2.0 if T>=4 else 1.0)")

    # v33.4 superposition pure-bitwise Tsetlin knobs (VSA-XOR + Signed Ternary-POPCNT)
    ap.add_argument("--v334-epochs", type=int, default=0, help="Override epoch count for v334 (0 = use --epochs)")
    ap.add_argument("--v334-xor-ctx", type=int, choices=[0, 1], default=1,
                    help="Enable Scoped VSA Permutation-XOR context slices x[23..30] (default: 1)")
    ap.add_argument("--v334-and-clauses", default=None,
                    help="Override v334 L<=2 AND clause counts per band, e.g. 3072,832,192 or 0,0,0")
    ap.add_argument("--v334-pop-clauses", default=None,
                    help="Override v334 Signed Ternary-POPCNT clause counts per band, e.g. 512,320,64 or 0,0,0")
    ap.add_argument("--v334-pop-nw", type=int, choices=[1, 2], default=2,
                    help="Words per Signed Ternary-POPCNT clause (1=64-bit, 2=128-bit dual-slot; default: 2)")
    ap.add_argument("--v334-pop-mode", type=int, choices=[1, 2], default=1,
                    help="POPCNT firing mode (1=binary threshold 0-mul, 2=graded 1..4; default: 1)")
    ap.add_argument("--v334-pop-z", type=int, default=8,
                    help="POPCNT initial binomial z-score in Q2 (6=1.5s, 8=2.0s, 10=2.5s; default: 8)")
    ap.add_argument("--v334-pop-t-inc", type=int, default=16,
                    help="Signed Ternary TA inclusion threshold (default: 16)")
    ap.add_argument("--v334-w-rsh", default=None,
                    help="Override v334 per-band w_rsh shifts (default: 1,0,0 for V<=512)")
    ap.add_argument("--v334-share-b2", action="store_true",
                    help="Share band-2 clauses from band 0 in v334")
    ap.add_argument("--v334-gen-head-mask", type=int, default=-1,
                    help="Override head mask during v334 generation (-1=model default, 8=H3-only, 0=backbone-only)")

    # v34 integer-minGRU bridge knobs
    ap.add_argument("--v34-epochs", type=int, default=0, help="Override epoch count for v34 (0 = use --epochs)")
    ap.add_argument("--v34-layers", type=int, default=0, help="Override v34 L (1..8; 0 = auto)")
    ap.add_argument("--v34-hidden", type=int, default=0, help="Override v34 H (mult of 16; 0 = auto)")
    ap.add_argument("--v34-fine-layers", type=int, default=0, help="Override v34 fine_layers (0 = auto)")
    ap.add_argument("--v34-fine-l0", type=int, default=0, help="Start layer for fine readout (0=bottom, -1=top)")
    ap.add_argument("--v34-w-bits", type=int, choices=[2, 4, 8], default=8,
                    help="v34 backbone precision (2=5-trits/B ternary + int4 TokEmb, 4=int4, 8=int8; default: 8)")
    ap.add_argument("--v34-head-bits", type=int, choices=[2, 4, 8], default=8,
                    help="v34 SemFreq tree head precision (2=5-trits/B ternary, 4=int4, 8=int8; default: 8)")
    ap.add_argument("--v34-shift", action="store_true",
                    help="Enable zero-byte 75/25 1-token channel shift on every v34 layer")
    ap.add_argument("--v34-spatial-bp", action="store_true",
                    help="Enable same-timestep instantaneous cross-layer gradient in v34 (strictly 0 BPTT)")
    ap.add_argument("--v34-resid", action="store_true",
                    help="Enable zero-byte variance-preserving residual skip on v34 layers l >= 1")
    ap.add_argument("--v34-wc-per-layer", action="store_true",
                    help="Use independent per-layer scales and packing on packed SemFreq head")
    ap.add_argument("--v34-gen-head-mask", type=int, default=-1,
                    help="Override head mask during v34 generation (-1=model default, 8=H3-only, 0=backbone-only)")
    ap.add_argument("--v34-coarse-cut", type=int, choices=[4, 5, 6, 7, 8, 9, 10], default=8,
                    help="Depth cutoff between coarse (all L layers) and fine (F layers) tree bands (default: 8)")
    ap.add_argument("--v34-chunk-len", type=int, default=256, help="v34/v341 RTRL chunk length (default: 256)")
    ap.add_argument("--v34-overlap", type=int, default=64, help="v34/v341 causal warmup overlap tokens (default: 64)")
    ap.add_argument("--v34-batch-chunks", type=int, default=0,
                    help="v34/v341 chunks per update (0 = auto: multiple of T >= 8 for full core utilization)")
    ap.add_argument("--v34-step-cell", type=int, default=128, help="v34 peak L1-Adam step for cell weights")
    ap.add_argument("--v34-step-emb", type=int, default=192, help="v34 peak L1-Adam step for TokEmb")
    ap.add_argument("--v34-step-tree", type=int, default=192, help="v34 peak L1-Adam step for SemFreq head")
    ap.add_argument("--v34-step-head", type=int, default=64, help="v34 peak L1-Adam step for H0-H3 gates")
    ap.add_argument("--v34-min-lr-ratio", type=float, default=0.15, help="v34/v341 cosine decay floor ratio (default: 0.15)")
    ap.add_argument("--v34-wd-sh", type=int, default=11, help="v34/v341 peak weight decay right-shift (default: 11)")
    ap.add_argument("--v34-no-wd-scale", action="store_true", help="Disable LR-coupled wd_sh scaling during cosine decay")
    ap.add_argument("--v34-in-rsh", type=int, default=0, help="Override v34 in_rsh (0 = auto)")
    ap.add_argument("--v34-rsh-c", type=int, default=0, help="Override v34 rsh_c (0 = auto)")
    ap.add_argument("--v34-rsh-f", type=int, default=0, help="Override v34 rsh_f (0 = auto)")
    ap.add_argument("--v34-save-train-ckpt", type=str, default="",
                    help="Optional path to save best full Q6+L1-Adam v34 training state for multi-stage resume")
    ap.add_argument("--v34-resume-train", type=str, default="",
                    help="Optional path to resume v34 from a saved full Q6+L1-Adam training checkpoint")
    ap.add_argument("--v34-resume-reset-opt", action="store_true",
                    help="Zero L1-Adam m/v buffers when resuming via --v34-resume-train")
    ap.add_argument("--v34-i4-cap-q6", type=int, default=8128,
                    help="v34 int4 Q6 master weight cap (8128=sc<=145 default; 14280=full uint8 sc<=255)")
    ap.add_argument("--no-svd-emb", action="store_true", help="Disable train-only PPMI-SVD TokEmb init for v34/v341")

    # v34.1 packed gated-minGRU + tied 2-level cluster knobs
    ap.add_argument("--v341-epochs", type=int, default=0, help="Override epoch count for v341 (0 = use --epochs)")
    ap.add_argument("--v341-w-mode", type=int, choices=[2, 4, 8], default=4,
                    help="v341 backbone weight packing (2=ternary 5-trits/B, 4=int4 2-vals/B, 8=int8; default: 4)")
    ap.add_argument("--v341-e-mode", type=int, choices=[4, 8], default=4,
                    help="v341 tied embedding packing (4=int4, 8=int8; default: 4)")
    ap.add_argument("--v341-layers", type=int, default=0, help="Override v341 L (1..8; 0 = auto)")
    ap.add_argument("--v341-d-model", type=int, default=0, help="Override v341 residual/emb width D (even; 0 = auto)")
    ap.add_argument("--v341-hidden", type=int, default=0, help="Override v341 recurrent width H (even; 0 = auto)")
    ap.add_argument("--v341-clusters", type=int, default=0, help="Override v341 cluster count C (power of 2; 0 = auto)")
    ap.add_argument("--v341-no-shift", action="store_true", help="Disable 75/25 1-token channel shift in v341")
    ap.add_argument("--v341-no-ogate", action="store_true", help="Disable output gate h*sig(Wo x) in v341")
    ap.add_argument("--v341-gen-head-mask", type=int, default=-1,
                    help="Override head mask during v341 generation (-1=model default, 8=H3-only, 0=backbone-only)")
    ap.add_argument("--v341-step-cell", type=int, default=64, help="v341 peak L1-Adam step for cell/proj weights (default: 64)")
    ap.add_argument("--v341-step-emb", type=int, default=96, help="v341 peak L1-Adam step for tied TokEmb (default: 96)")
    ap.add_argument("--v341-step-cls", type=int, default=64, help="v341 peak L1-Adam step for cluster head (default: 64)")
    ap.add_argument("--v341-step-head", type=int, default=32, help="v341 peak L1-Adam step for H0-H3 gates (default: 32)")
    ap.add_argument("--v341-in-rsh", type=int, default=0, help="Override v341 in_rsh (0 = auto)")
    ap.add_argument("--v341-wp-rsh", type=int, default=0, help="Override v341 wp_rsh (0 = auto)")
    ap.add_argument("--v341-rsh-cls", type=int, default=0, help="Override v341 rsh_cls (0 = auto)")
    ap.add_argument("--v341-rsh-tok", type=int, default=0, help="Override v341 rsh_tok (0 = auto)")

    # Eval, generation & outputs
    ap.add_argument("--gen-len", type=int, default=80, help="Tokens to generate per rollout prompt (default: 80)")
    ap.add_argument("--n-heldout-prompts", type=int, default=15, help="Held-out val prompts for rollout metrics (default: 15)")
    ap.add_argument("--skip-ablations", action="store_true", help="Skip W=256/noH ablation evals")
    ap.add_argument("--skip-rollouts", action="store_true", help="Skip story prompt and held-out rollout generation")
    ap.add_argument("--ckpt-dir", default="/tmp/ts300k_ckpts", help="Directory for best-val packed .npz bundles")
    ap.add_argument("--ckpt", default=None, help="Checkpoint path for --mode eval or --mode generate")
    ap.add_argument("--prompts", default=None, help="Custom prompts separated by || for --mode generate")
    ap.add_argument("--out-log", default=None, help="Optional privacy-safe text log output path")
    ap.add_argument("--append-log", action="store_true", help="Append to --out-log instead of overwriting")
    ap.add_argument("--out-json", default=None, help="Optional JSON summary output path")
    args = ap.parse_args()

    if args.mode == "generate":
        cmd_generate(args)
        return
    if args.mode == "eval":
        cmd_eval(args)
        return

    tee = _Tee(Path(args.out_log) if args.out_log else None, append=args.append_log)
    data = load_or_prepare_tinystories(
        vocab_size=args.vocab_size,
        lowercase=(args.case == "lower"),
        train_tokens=args.train_tokens,
        val_bytes_target=args.val_bytes,
        bpe_sample_chars=args.bpe_sample_chars,
        svd_tokens=args.svd_tokens,
        cache_dir=Path(args.cache_dir),
        train_file=(Path(args.train_file) if args.train_file else None),
        val_file=(Path(args.val_file) if args.val_file else None),
        rebuild_cache=args.rebuild_cache,
        tee=tee,
        use_eot=args.use_eot,
    )
    sig = build_sigmoid_lut_q16()
    lsig = build_log_sig_lut_q9()
    elut = build_exp_lut_q16()

    results: list[dict[str, Any]] = []
    if args.backend in ("v33", "both", "all"):
        results.append(train_v33(data, args, sig, lsig, elut, tee))
    if args.backend in ("v334", "all"):
        results.append(train_v334(data, args, sig, lsig, elut, tee))
    if args.backend in ("v34", "both", "all"):
        results.append(train_v34(data, args, sig, lsig, elut, tee))
    if args.backend in ("v341", "all"):
        results.append(train_v341(data, args, sig, lsig, elut, tee))

    tee.write("\n" + "=" * 108)
    tee.write(
        f"[Summary] TinyStories <= {args.max_bytes/1024:.1f} KiB | {data['source']} | "
        f"V={args.vocab_size} | budget_mode={args.budget_mode} | doc_reset={not args.no_doc_reset}"
    )
    tee.write("=" * 108)
    tee.write(
        f"{'Model':30s} | {'KiB':>6s} | {'TokSteps':>8s} | {'Val-Full nat64':>14s} | "
        f"{'Val-100K':>8s} | {'Val-12K':>7s} | {'PPL':>6s} | {'T1':>6s} | {'1c us/tok':>9s} | {'Train s':>7s}"
    )
    tee.write("-" * 108)
    for r in results:
        nm = f"{r['backend']} {r['preset']}"
        tee.write(
            f"{nm:30s} | {r['accounting']['strict_total_bytes']/1024:6.1f} | "
            f"{r['total_tok_steps']/1e6:7.2f}M | "
            f"{r['val_full_nat64']:14.4f} | {r['val_100k_nat64']:8.4f} | "
            f"{r['val_12k_nat64']:7.4f} | {r['val_full_ppl']:6.2f} | "
            f"{r['val_full_t1']:5.2f}% | "
            f"{r['decode_us_tok_1c']:9.2f} | {r['train_sec']:7.1f}"
        )
    tee.write(
        "Note: Compare external models (e.g. ~300 KiB ternary minGRU SSM) via lossless BPB (nat64) on the\n"
        "      same official validation split & ASCII casing, and note any difference in training token count."
    )

    if args.out_json:
        jp = Path(args.out_json)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps({"results": results}, indent=2) + "\n", encoding="utf-8")
        tee.write(f"[Saved JSON] {jp}")


if __name__ == "__main__":
    main()
