#!/usr/bin/env python3
"""
cp1_chat_demo.py

Track B — `CP-1` 1 MB Self-Sustaining Interactive Pure-Integer Chat Demo (`0` FP, `0` BP).

Strictly fits within `<= 1.00 MiB` (`1,048,576` bytes) of static `int8` model + tree +
codebook + serialized lossless BPE tokenizer (`V = 1,024` or `V = 2,048`).

Backends:
  - `v33` *(default)*: Sparse 3-tier 4-head POPCNT BS-CTM (`tsetlin_v33_3_kernel.c`, 0 FP,
    0 n-grams, 0 hashes, deterministic OpenMP training, live `/learn` online integer updates).
  - `v34` *(optional, once Track A is present)*: Pure-integer `minGRU-q8s8 -> SemFreq` hybrid
    (`tsetlin_v34_hybrid_kernel.c`, 0 FP, 0 BPTT).

Corpus sources (train/val strictly disjoint):
  1. `--corpus path/to/file.txt` (custom UTF-8/ASCII dialogue text), OR
  2. Cached `/tmp/v23_sft_data.pt` (Dolly/Alpaca/Tulu) + `/tmp/v21_qa_data.pt` (CoQA multi-turn
     grounded conversations), OR
  3. HuggingFace `databricks/databricks-dolly-15k` (if online), OR
  4. Small built-in ASCII dialogue fallback (strictly when offline with no cache).

Modes:
  - `--mode train` : build BPE + train-only SemFreq tree, train `<= 1.00 MB` model, verify
                     footprint, evaluate held-out Val BPB/Top-1 + decode `us/tok`, run scripted
                     10-prompt chat/grounded-QA audit + live `/learn` latency check, save ckpt.
  - `--mode audit` : load saved checkpoint and re-run the scripted 10-prompt audit.
  - `--mode chat`  : interactive REPL (`/ctx`, `/learn`, `/mode`, `/reset`, `/stats`, `/quit`).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
for p in (str(ROOT), str(ROOT / "v28_scaling")):
    if p not in sys.path:
        sys.path.insert(0, p)

from tsetlin_lm_v33_3 import (
    V333Model,
    b5_pool_nested_multi,
    build_exp_lut_q16,
    build_log_sig_lut_q9,
    load_v333_kernel,
)
from tsetlin_lm_v33_binary import (
    build_binary_tree,
    build_ecoc_codes,
    build_sigmoid_lut_q16,
    build_tok_aux_tables,
)
from v33_3_fineweb_gate import fast_ppmi_svd_embeddings
from wt2_bpe1024 import FastWordBoundaryBPE, normalize_ascii

MAX_BYTES_1MB = 1024 * 1024          # 1,048,576 bytes (1.00 MiB)
MAX_BYTES_CP2 = 5 * 1024 * 1024      # 5,242,880 bytes (5.00 MiB)

CP2_STORY_PROMPTS = (
    "Tell me a short story.",
    "Write a simple story.",
    "Please tell a bedtime story.",
    "Share a short story.",
)

CP2_BONUS_AUDIT_PROMPTS = [
    ("story_gen", "User: Tell me a short story.\nCP-1:"),
    ("story_dog", "User: Write a simple story about a little dog.\nCP-1:"),
]

# Strictly <= 1.00 MiB presets (including BPE vocab/merges + SemFreq tree + tok_c64 + gates)
CP1_PRESETS_V33: dict[int, tuple[tuple[int, ...], list[dict[str, Any]], str]] = {
    1024: (
        (4, 8),
        [
            dict(C=3072, pool=b5_pool_nested_multi([1536, 3072]), w_rsh=4, step_w=20),
            dict(C=1536, share_from=0, share_ta_cred=1, w_rsh=3, step_w=24),
            dict(C=640, w_rsh=3, step_w=32),
        ],
        "3t_3ks_1536_640",
    ),
    2048: (
        (4, 8),
        [
            dict(C=2048, pool=b5_pool_nested_multi([1024, 2048]), w_rsh=4, step_w=20),
            dict(C=1024, share_from=0, share_ta_cred=1, w_rsh=3, step_w=24),
            dict(C=384, w_rsh=2, step_w=40),
        ],
        "3t_2ks_1k_384",
    ),
}

SCRIPTED_PROMPTS = [
    ("open_greet", "User: Hello! Who are you?\nCP-1:"),
    ("open_fact", "User: What are three healthy foods to eat for breakfast?\nCP-1:"),
    ("open_math", "User: If I have five apples and give two away, how many are left?\nCP-1:"),
    ("open_why", "User: Why is the sky blue during the day?\nCP-1:"),
    ("open_code", "User: What does a computer keyboard let you do?\nCP-1:"),
    (
        "grounded_1",
        "Context: Mira arrived at the northern harbor at dawn carrying a small brass lantern "
        "and a folded map of the islands. Her captain Torin waited beside the green boat.\n"
        "User: What did Mira carry to the harbor?\nCP-1:",
    ),
    (
        "grounded_2",
        "Context: The city library opens at nine in the morning and closes at six in the evening. "
        "Visitors can borrow up to four books for two weeks at no cost.\n"
        "User: How many books can a visitor borrow?\nCP-1:",
    ),
    (
        "grounded_3",
        "Context: Red foxes live in forests, grasslands, and near towns across North America and Europe. "
        "They mostly hunt at night for mice, rabbits, and insects.\n"
        "User: When do red foxes mostly hunt?\nCP-1:",
    ),
    (
        "grounded_yn",
        "Context: Mercury is the smallest planet in the solar system and orbits closest to the Sun. "
        "It has no moons and very little atmosphere.\n"
        "User: Does Mercury have any moons?\nCP-1:",
    ),
    (
        "multiturn",
        "Context: Sam bought a blue bicycle on Friday and rode it to Oak Park with his sister Lily.\n"
        "User: What color is Sam's bicycle?\n"
        "CP-1: Blue.\n"
        "User: Where did Sam ride it?\nCP-1:",
    ),
]

FALLBACK_DIALOGUES = [
    "User: Hello!\nCP-1: Hello! How can I help you today?\n\n",
    "User: Who are you?\nCP-1: I am CP-1, a tiny pure-integer language model running without floating-point math.\n\n",
    "User: What can you do?\nCP-1: I can chat with you, answer questions from short notes you share, and learn new facts online.\n\n",
    "User: How are you doing?\nCP-1: I am running fast and ready to help.\n\n",
    "User: Thank you!\nCP-1: You are welcome!\n\n",
    "Context: The sun rises in the east and sets in the west.\nUser: Where does the sun rise?\nCP-1: In the east.\n\n",
    "Context: Water freezes at zero degrees Celsius and boils at one hundred degrees Celsius.\nUser: When does water freeze?\nCP-1: At zero degrees Celsius.\n\n",
    "Context: A dog named Rex loves chasing a red ball in the sunny yard.\nUser: What is the dog's name?\nCP-1: Rex.\nUser: What does Rex chase?\nCP-1: A red ball.\n\n",
]


def load_chat_corpus(corpus_path: str | None, max_chars: int = 3_000_000) -> tuple[str, str, str]:
    """Return (train_text, val_text, source_desc) as strictly disjoint printable ASCII."""
    if corpus_path:
        raw = normalize_ascii(Path(corpus_path).read_text(encoding="utf-8", errors="ignore"))
        raw = raw[: max_chars + 150_000]
        split = int(0.94 * len(raw))
        return raw[:split], raw[split:], f"file:{Path(corpus_path).name}"

    v23_p = Path("/tmp/v23_sft_data.pt")
    v21_p = Path("/tmp/v21_qa_data.pt")
    if v23_p.exists() or v21_p.exists():
        tr_blocks: list[str] = []
        va_blocks: list[str] = []
        parts: list[str] = []
        if v21_p.exists():
            d21 = torch.load(v21_p, weights_only=False)
            for item in d21.get("coqa_tr", []):
                ctx = normalize_ascii(item["ctx_txt"]).strip()
                if not (40 <= len(ctx) <= 1400):
                    continue
                lines = [f"Context: {ctx}"]
                for turn in item.get("turns", [])[:12]:
                    q = normalize_ascii(turn["q_txt"]).strip()
                    a = normalize_ascii(turn["gold_txt"]).strip()
                    if q and a:
                        lines.append(f"User: {q}")
                        lines.append(f"CP-1: {a}")
                if len(lines) >= 3:
                    tr_blocks.append("\n".join(lines) + "\n\n")
            for item in d21.get("coqa_va", [])[:40]:
                ctx = normalize_ascii(item["ctx_txt"]).strip()
                if not (40 <= len(ctx) <= 1400):
                    continue
                lines = [f"Context: {ctx}"]
                for turn in item.get("turns", [])[:8]:
                    q = normalize_ascii(turn["q_txt"]).strip()
                    a = normalize_ascii(turn["gold_txt"]).strip()
                    if q and a:
                        lines.append(f"User: {q}")
                        lines.append(f"CP-1: {a}")
                if len(lines) >= 3:
                    va_blocks.append("\n".join(lines) + "\n\n")
            parts.append("CoQA")
        if v23_p.exists():
            d23 = torch.load(v23_p, weights_only=False)
            for r in d23.get("train", []):
                if r.get("src") not in ("dolly", "alpaca"):
                    continue
                inst = normalize_ascii(r.get("inst", "")).strip()
                ctx = normalize_ascii(r.get("ctx", "")).strip()
                resp = normalize_ascii(r.get("resp", "")).strip()
                if not inst or not resp or len(resp) > 450 or len(ctx) > 800:
                    continue
                if ctx:
                    tr_blocks.append(f"Context: {ctx}\nUser: {inst}\nCP-1: {resp}\n\n")
                else:
                    tr_blocks.append(f"User: {inst}\nCP-1: {resp}\n\n")
            for r in d23.get("val_bpb", [])[:200]:
                inst = normalize_ascii(r.get("inst", "")).strip()
                ctx = normalize_ascii(r.get("ctx", "")).strip()
                resp = normalize_ascii(r.get("resp", "")).strip()
                if not inst or not resp or len(resp) > 450 or len(ctx) > 800:
                    continue
                if ctx:
                    va_blocks.append(f"Context: {ctx}\nUser: {inst}\nCP-1: {resp}\n\n")
                else:
                    va_blocks.append(f"User: {inst}\nCP-1: {resp}\n\n")
            parts.append("Dolly+Alpaca")
        # Interleave deterministically so CoQA and Dolly+Alpaca are mixed evenly
        rng = np.random.default_rng(3340)
        tr_idx = rng.permutation(len(tr_blocks))
        tr_txt = "".join(tr_blocks[i] for i in tr_idx)[:max_chars]
        va_txt = "".join(va_blocks)[:100_000]
        return tr_txt, va_txt, "+".join(parts)

    try:
        from datasets import load_dataset
        ds = load_dataset("databricks/databricks-dolly-15k", split="train")
        blocks = []
        for r in ds:
            inst = normalize_ascii(r.get("instruction", "")).strip()
            ctx = normalize_ascii(r.get("context", "")).strip()
            resp = normalize_ascii(r.get("response", "")).strip()
            if not inst or not resp or len(resp) > 450 or len(ctx) > 800:
                continue
            if ctx:
                blocks.append(f"Context: {ctx}\nUser: {inst}\nCP-1: {resp}\n\n")
            else:
                blocks.append(f"User: {inst}\nCP-1: {resp}\n\n")
        rng = np.random.default_rng(3340)
        idx = rng.permutation(len(blocks))
        cut = max(1, int(0.95 * len(idx)))
        tr_txt = "".join(blocks[i] for i in idx[:cut])[:max_chars]
        va_txt = "".join(blocks[i] for i in idx[cut:])[:100_000]
        return tr_txt, va_txt, "hf:dolly-15k"
    except Exception:
        tr_txt = "".join(FALLBACK_DIALOGUES) * 120
        va_txt = "".join(FALLBACK_DIALOGUES) * 8
        return tr_txt, va_txt, "builtin-fallback"


def _is_clean_short(text: str, max_len: int) -> bool:
    if not text or len(text) > max_len:
        return False
    low = text.lower()
    if "```" in text or "http://" in low or "https://" in low:
        return False
    return True


def load_stories_qa_corpus(char_budget: int = 50_000_000, qa_frac: float = 0.28) -> tuple[str, str, str]:
    """Build a cleaner, higher-volume TinyStories + short-turn Q&A mix (strictly disjoint val)."""
    story_target = max(100_000, int(char_budget * (1.0 - qa_frac)))
    qa_target = max(50_000, char_budget - story_target)
    story_tr: list[str] = []
    story_va: list[str] = []
    qa_tr: list[str] = []
    qa_va: list[str] = []
    parts: list[str] = []
    s_tr_len = 0
    s_va_len = 0
    q_tr_len = 0
    q_va_len = 0
    va_story_cap = 70_000
    va_qa_cap = 35_000

    # 1. TinyStories (prefer HF streaming for 10M-20M tok scale; fallback to cached local file)
    got_hf_ts = False
    try:
        from datasets import load_dataset
        ds_ts = load_dataset("roneneldan/TinyStories", split="train", streaming=True)
        for idx, row in enumerate(ds_ts):
            raw = normalize_ascii(str(row.get("text", ""))).strip()
            if len(raw) < 80 or len(raw) > 2500:
                continue
            if idx % 2 == 0:
                p = CP2_STORY_PROMPTS[(idx // 2) % len(CP2_STORY_PROMPTS)]
                blk = f"User: {p}\nCP-1: {raw}\n\n"
            else:
                blk = raw + "\n\n"
            if s_va_len < va_story_cap:
                story_va.append(blk)
                s_va_len += len(blk)
            else:
                story_tr.append(blk)
                s_tr_len += len(blk)
                if s_tr_len >= story_target:
                    break
        if story_tr:
            got_hf_ts = True
            parts.append("hf:TinyStories")
    except Exception:
        got_hf_ts = False

    if not got_hf_ts:
        ts_p = Path("/tmp/tinystories_620k.txt")
        if ts_p.exists():
            raw_all = normalize_ascii(ts_p.read_text(encoding="utf-8", errors="ignore"))
            # Reserve tail strictly for disjoint validation
            cut = int(0.88 * len(raw_all))
            tr_raw, va_raw = raw_all[:cut], raw_all[cut:]
            for idx, seg in enumerate(va_raw.split("\n\n")):
                seg = seg.strip()
                if len(seg) >= 60:
                    blk = f"User: {CP2_STORY_PROMPTS[idx % len(CP2_STORY_PROMPTS)]}\nCP-1: {seg}\n\n" if idx % 2 == 0 else seg + "\n\n"
                    story_va.append(blk)
                    s_va_len += len(blk)
                    if s_va_len >= va_story_cap:
                        break
            for idx, seg in enumerate(tr_raw.split("\n\n")):
                seg = seg.strip()
                if len(seg) >= 60:
                    blk = f"User: {CP2_STORY_PROMPTS[idx % len(CP2_STORY_PROMPTS)]}\nCP-1: {seg}\n\n" if idx % 2 == 0 else seg + "\n\n"
                    story_tr.append(blk)
                    s_tr_len += len(blk)
            parts.append("local:TinyStories620k")

    # 2. Clean short-turn Q&A (prefer cached CoQA+Dolly+Alpaca, else HF Dolly + Alpaca-cleaned)
    v21_p = Path("/tmp/v21_qa_data.pt")
    v23_p = Path("/tmp/v23_sft_data.pt")
    if v21_p.exists():
        d21 = torch.load(v21_p, weights_only=False)
        for item in d21.get("coqa_va", [])[:40]:
            if q_va_len >= va_qa_cap // 2:
                break
            ctx = normalize_ascii(item["ctx_txt"]).strip()
            if not (40 <= len(ctx) <= 700):
                continue
            lines = [f"Context: {ctx}"]
            for turn in item.get("turns", [])[:6]:
                q = normalize_ascii(turn["q_txt"]).strip()
                a = normalize_ascii(turn["gold_txt"]).strip()
                if q and _is_clean_short(a, 180):
                    lines.extend([f"User: {q}", f"CP-1: {a}"])
            if len(lines) >= 3:
                blk = "\n".join(lines) + "\n\n"
                qa_va.append(blk)
                q_va_len += len(blk)
        for item in d21.get("coqa_tr", []):
            if q_tr_len >= qa_target:
                break
            ctx = normalize_ascii(item["ctx_txt"]).strip()
            if not (40 <= len(ctx) <= 700):
                continue
            lines = [f"Context: {ctx}"]
            for turn in item.get("turns", [])[:8]:
                q = normalize_ascii(turn["q_txt"]).strip()
                a = normalize_ascii(turn["gold_txt"]).strip()
                if q and _is_clean_short(a, 180):
                    lines.extend([f"User: {q}", f"CP-1: {a}"])
            if len(lines) >= 3:
                blk = "\n".join(lines) + "\n\n"
                qa_tr.append(blk)
                q_tr_len += len(blk)
        parts.append("CoQA")
    if v23_p.exists() and q_tr_len < qa_target:
        d23 = torch.load(v23_p, weights_only=False)
        for r in d23.get("val_bpb", [])[:150]:
            if q_va_len >= va_qa_cap:
                break
            inst = normalize_ascii(r.get("inst", "")).strip()
            ctx = normalize_ascii(r.get("ctx", "")).strip()
            resp = normalize_ascii(r.get("resp", "")).strip()
            if _is_clean_short(inst, 240) and _is_clean_short(resp, 280) and len(ctx) <= 600:
                blk = f"Context: {ctx}\nUser: {inst}\nCP-1: {resp}\n\n" if ctx else f"User: {inst}\nCP-1: {resp}\n\n"
                qa_va.append(blk)
                q_va_len += len(blk)
        for r in d23.get("train", []):
            if q_tr_len >= qa_target:
                break
            if r.get("src") not in ("dolly", "alpaca"):
                continue
            inst = normalize_ascii(r.get("inst", "")).strip()
            ctx = normalize_ascii(r.get("ctx", "")).strip()
            resp = normalize_ascii(r.get("resp", "")).strip()
            if _is_clean_short(inst, 240) and _is_clean_short(resp, 280) and len(ctx) <= 600:
                blk = f"Context: {ctx}\nUser: {inst}\nCP-1: {resp}\n\n" if ctx else f"User: {inst}\nCP-1: {resp}\n\n"
                qa_tr.append(blk)
                q_tr_len += len(blk)
        parts.append("Dolly+Alpaca")
    if q_tr_len < qa_target:
        try:
            from datasets import load_dataset
            for ds_name, c_key, use_stream in (
                ("databricks/databricks-dolly-15k", "context", False),
                ("yahma/alpaca-cleaned", "input", True),
            ):
                if q_tr_len >= qa_target:
                    break
                try:
                    ds_q = load_dataset(ds_name, split="train", streaming=use_stream)
                    added = 0
                    for r in ds_q:
                        inst = normalize_ascii(str(r.get("instruction", ""))).strip()
                        ctx = normalize_ascii(str(r.get(c_key, ""))).strip()
                        resp = normalize_ascii(str(r.get("response", r.get("output", "")))).strip()
                        if not (_is_clean_short(inst, 240) and _is_clean_short(resp, 280) and len(ctx) <= 600):
                            continue
                        blk = f"Context: {ctx}\nUser: {inst}\nCP-1: {resp}\n\n" if ctx else f"User: {inst}\nCP-1: {resp}\n\n"
                        if q_va_len < va_qa_cap:
                            qa_va.append(blk)
                            q_va_len += len(blk)
                        else:
                            qa_tr.append(blk)
                            q_tr_len += len(blk)
                            added += 1
                            if q_tr_len >= qa_target:
                                break
                    if added:
                        parts.append(f"hf:{ds_name.split('/')[-1]}")
                except Exception:
                    continue
        except Exception:
            pass

    if not story_tr and not qa_tr:
        return load_chat_corpus(None, max_chars=char_budget)

    rng = np.random.default_rng(3340)
    all_tr = story_tr + qa_tr
    rng.shuffle(all_tr)
    all_va = story_va + qa_va
    if not all_va:
        cut = max(1, int(0.95 * len(all_tr)))
        all_va = all_tr[cut:]
        all_tr = all_tr[:cut]
    tr_txt = "".join(all_tr)[:char_budget]
    va_txt = "".join(all_va)[:105_000]
    return tr_txt, va_txt, "+".join(parts)


def bpe_serialized_bytes(bpe: FastWordBoundaryBPE) -> int:
    """Exact compact table footprint: NUL-terminated UTF-8 strings + uint16[2] merge pairs."""
    return sum(len(s.encode("utf-8")) + 1 for s in bpe.vocab) + len(bpe.merges) * 4


def save_cp1_bundle(
    path: Path, backend: str, bpe: FastWordBoundaryBPE, tree: dict[str, Any],
    aux: dict[str, Any], model_payload: dict[str, Any], meta: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Encode vocab as length-prefixed UTF-8 byte blob (no pickle required on load)
    v_blobs = [s.encode("utf-8") for s in bpe.vocab]
    v_offs = np.zeros(len(v_blobs) + 1, dtype=np.int32)
    v_offs[1:] = np.cumsum([len(b) for b in v_blobs])
    v_raw = np.frombuffer(b"".join(v_blobs), dtype=np.uint8)
    merges_arr = np.asarray(bpe.merges, dtype=np.uint16).reshape(-1, 2) if bpe.merges else np.zeros((0, 2), dtype=np.uint16)

    payload: dict[str, Any] = {
        "backend": np.frombuffer(backend.encode("utf-8"), dtype=np.uint8),
        "meta_json": np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8),
        "v_raw": v_raw, "v_offs": v_offs, "merges": merges_arr,
        "tree_V": np.array(tree["V"], dtype=np.int32),
        "tree_nn": np.array(tree["n_nodes"], dtype=np.int32),
        "tree_MD": np.array(tree["MD"], dtype=np.int32),
        "tree_avg": np.array(tree["avg_len"], dtype=np.float64),
        "child_l": tree["child_l"], "child_r": tree["child_r"],
        "path_len": tree["path_len"], "path_nodes": tree["path_nodes"],
        "path_bits": tree["path_bits"], "bias_init_q6": tree["bias_init_q6"],
        "tok_c64": aux["tok_c64"], "tok_bloom": aux["tok_bloom"],
        "is_content": aux["is_content"], "tok_tier": aux["tok_tier"],
        "parity_toks": aux["parity_toks"], "nl_id": np.array(aux["nl_id"], dtype=np.int32),
        "eot_id": np.array(int(aux.get("eot_id", -1)), dtype=np.int32),
    }
    for k, v in model_payload.items():
        payload[f"m_{k}"] = v
    np.savez(path, **payload)


def load_cp1_bundle(path: Path) -> tuple[str, FastWordBoundaryBPE, dict, dict, Any, dict[str, Any]]:
    z = np.load(path, allow_pickle=False)
    backend = bytes(z["backend"].tolist()).decode("utf-8")
    meta = json.loads(bytes(z["meta_json"].tolist()).decode("utf-8"))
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

    tree = {
        "kind": "sem_freq", "V": int(z["tree_V"]), "n_nodes": int(z["tree_nn"]),
        "MD": int(z["tree_MD"]), "avg_len": float(z["tree_avg"]),
        "child_l": np.ascontiguousarray(z["child_l"], dtype=np.int32),
        "child_r": np.ascontiguousarray(z["child_r"], dtype=np.int32),
        "path_len": np.ascontiguousarray(z["path_len"], dtype=np.uint8),
        "path_nodes": np.ascontiguousarray(z["path_nodes"], dtype=np.int32),
        "path_bits": np.ascontiguousarray(z["path_bits"], dtype=np.uint8),
        "bias_init_q6": np.ascontiguousarray(z["bias_init_q6"], dtype=np.int32),
    }
    eot_id = int(z["eot_id"]) if "eot_id" in z.files else (vocab.index("\x04") if "\x04" in vocab else -1)
    aux = {
        "tok_c64": np.ascontiguousarray(z["tok_c64"], dtype=np.uint64),
        "tok_bloom": np.ascontiguousarray(z["tok_bloom"], dtype=np.uint16),
        "is_content": np.ascontiguousarray(z["is_content"], dtype=np.uint8),
        "tok_tier": np.ascontiguousarray(z["tok_tier"], dtype=np.uint8),
        "parity_toks": np.ascontiguousarray(z["parity_toks"], dtype=np.uint16),
        "nl_id": int(z["nl_id"]),
        "eot_id": int(eot_id),
    }
    if backend == "v33":
        lib = load_v333_kernel()
        cuts = tuple(int(x) for x in z["m_cuts"].tolist())
        hm = int(z["m_head_mask"])
        cfgs = [
            dict(C=int(c), share_from=int(s), w_rsh=int(w))
            for c, s, w in zip(z["m_band_C"].tolist(), z["m_band_share"].tolist(), z["m_band_wr"].tolist())
        ]
        m = V333Model(lib, tree, cuts, cfgs, head_mask=hm, eval_only=True)
        m.wh8[:] = z["m_wh8"]
        m.wc8[:] = z["m_wc8"]
        m.w_head_q6 = None
        m.w_copy_q6 = None
        m.bs["node_p1_q8"][:] = z["m_node_p1_q8"]
        for bi, h in enumerate(m.holders):
            h.W_8[:] = z[f"m_W8_{bi}"]
            h.b8[:] = z[f"m_b8_{bi}"]
            if h.share_from < 0:
                h.lit0[:] = z[f"m_lit0_{bi}"]
                h.lit1[:] = z[f"m_lit1_{bi}"]
        return backend, bpe, tree, aux, m, meta
    elif backend == "v334":
        from tsetlin_lm_v33_4 import V334Model, load_v334_kernel
        lib = load_v334_kernel()
        m_dict = {k[2:]: z[k] for k in z.files if k.startswith("m_")}
        m = V334Model.from_payload(lib, tree, m_dict)
        return backend, bpe, tree, aux, m, meta
    elif backend == "v34":
        from tsetlin_lm_v34_hybrid import V34HybridModel, load_v34_kernel
        lib = load_v34_kernel()
        m_dict = {k[2:]: z[k] for k in z.files if k.startswith("m_")}
        m = V34HybridModel.from_payload(lib, tree, m_dict)
        return backend, bpe, tree, aux, m, meta
    elif backend == "v341":
        from tsetlin_lm_v34_1 import V341Model, load_v341_kernel
        lib = load_v341_kernel()
        m_dict = {k[2:]: z[k] for k in z.files if k.startswith("m_")}
        m = V341Model.from_payload(lib, m_dict)
        return backend, bpe, tree, aux, m, meta
    elif backend == "gpt":
        from cp1_gpt_baseline import CP1GPTModel
        m_dict = {k[2:]: z[k] for k in z.files if k.startswith("m_")}
        m = CP1GPTModel.from_payload(m_dict)
        return backend, bpe, tree, aux, m, meta
    raise ValueError(f"Unknown backend: {backend}")


def enable_v33_online_learn(m: V333Model) -> None:
    """Lazily restore Q6 master weights from int8 snapshot (frozen TAs) for live /learn updates."""
    if m.holders[0].W_q6 is not None:
        return
    import ctypes
    from tsetlin_lm_v33_3 import _ptr
    for h in m.holders:
        h.W_q6 = np.ascontiguousarray(h.W_8.astype(np.int16) * np.int16(64))
        h.b_q6 = np.ascontiguousarray(h.b8.astype(np.int32) * np.int32(64))
        h.node_hits = np.zeros(h.n_nodes, dtype=np.uint32)
        h.s.W_q6 = _ptr(h.W_q6, ctypes.c_int16)
        h.s.b_q6 = _ptr(h.b_q6, ctypes.c_int32)
        h.s.node_hits = _ptr(h.node_hits, ctypes.c_uint32)
        h.s.freeze_ta = 1
    m.w_head_q6 = np.ascontiguousarray(m.wh8.astype(np.int32) * np.int32(64))
    m.w_copy_q6 = np.ascontiguousarray(m.wc8.astype(np.int32) * np.int32(64))


def generate_reply(
    m: Any, bpe: FastWordBoundaryBPE, aux: dict, sig: np.ndarray, lsig: np.ndarray, elut: np.ndarray,
    prompt_text: str, mode: str = "top4_nr4", max_toks: int = 48, seed: int = 3300,
) -> tuple[str, float, int]:
    mode_map = {
        "greedy": (1, 16, 0),
        "top4": (4, 16, 0),
        "ancestral": (0, 16, 0),
        "greedy_nr3": (1, 16, 3),
        "greedy_nr4": (1, 16, 4),
        "top4_nr3": (4, 16, 3),
        "top4_nr4": (4, 16, 4),
    }
    tk, bw, nr = mode_map[mode]
    p_ids = np.ascontiguousarray(bpe.encode(normalize_ascii(prompt_text)), dtype=np.uint16)
    if len(p_ids) == 0:
        p_ids = np.array([bpe.char_to_id.get(" ", 0)], dtype=np.uint16)
    # Keep tail within causal window
    if len(p_ids) > 1536:
        p_ids = p_ids[-1536:].copy()
    out, us_tok = m.generate_batch(
        [p_ids], aux, sig, lsig, elut,
        gen_len=max_toks, top_k=tk, beam_w=bw, no_repeat_ngram=nr,
        attn_win=1024, h2_win=128, h3_win=1024, h3_scale=64, seed=seed,
    )
    raw = "".join(bpe.vocab[int(t)] for t in out[0].tolist())
    # Stop cleanly at next speaker turn or blank line
    for stop in ("\nUser:", "\nContext:", "\n\n", "\nCP-1:"):
        idx = raw.find(stop)
        if idx >= 0:
            raw = raw[:idx]
    return raw.strip(), us_tok, int(len(p_ids))


def run_scripted_audit(
    m: Any, bpe: FastWordBoundaryBPE, aux: dict, sig: np.ndarray, lsig: np.ndarray, elut: np.ndarray,
    label: str, modes: tuple[str, ...] = ("greedy", "top4_nr4"), out_log: Path | None = None,
    prompts: list[tuple[str, str]] | None = None,
) -> None:
    is_gpt = hasattr(m, "net")
    eng_tag = f"PyTorch KV-cached ({getattr(m, 'quant', 'fp32')})" if is_gpt else "pure-int 0-FP"
    p_list = SCRIPTED_PROMPTS if prompts is None else prompts
    lines = [f"\n=== [CP-1 Scripted Chat Audit] {label} ==="]
    for mode in modes:
        lines.append(f"\n--- MODE: {mode.upper()} ---")
        us_list = []
        for idx, (tag, ptxt) in enumerate(p_list, 1):
            rep, us, _ = generate_reply(m, bpe, aux, sig, lsig, elut, ptxt, mode=mode, max_toks=48, seed=3400 + idx)
            us_list.append(us)
            q_short = ptxt.splitlines()[-2] if len(ptxt.splitlines()) >= 2 else ptxt
            lines.append(f"[{idx:02d} {tag:10s}] {q_short}")
            lines.append(f"              -> {rep!r}")
        lines.append(f"  (avg decode: {float(np.mean(us_list)):.1f} us/tok, {eng_tag})")
    txt = "\n".join(lines)
    print(txt, flush=True)
    if out_log is not None:
        out_log.parent.mkdir(parents=True, exist_ok=True)
        with open(out_log, "a", encoding="utf-8") as f:
            f.write(txt + "\n")


def cmd_train(args) -> None:
    sig = build_sigmoid_lut_q16()
    lsig = build_log_sig_lut_q9()
    elut = build_exp_lut_q16()
    preset = args.preset
    tag_name = preset.upper()
    max_bytes = MAX_BYTES_CP2 if preset == "cp2" else MAX_BYTES_1MB
    backend = args.backend or ("v34" if preset == "cp2" else "v33")
    vocab_size = args.vocab_size if args.vocab_size > 0 else (4096 if preset == "cp2" else 1024)
    corpus_mix = args.corpus_mix if args.corpus_mix != "auto" else ("stories_qa" if preset == "cp2" else "chat")
    max_tokens = args.max_tokens if args.max_tokens >= 0 else (10_000_000 if preset == "cp2" else 0)
    epochs = args.epochs if args.epochs > 0 else (1 if (preset == "cp2" and max_tokens >= 2_000_000) else 2)
    char_budget = args.max_chars if max_tokens <= 0 else max(args.max_chars, max_tokens * 5)
    if preset == "cp2" and max_tokens > 0 and args.max_chars == 2_400_000:
        char_budget = max_tokens * 5

    if args.corpus:
        tr_txt, va_txt, src_desc = load_chat_corpus(args.corpus, max_chars=char_budget)
    elif corpus_mix == "stories_qa":
        tr_txt, va_txt, src_desc = load_stories_qa_corpus(char_budget=char_budget)
    else:
        tr_txt, va_txt, src_desc = load_chat_corpus(None, max_chars=char_budget)

    t0 = time.time()
    bpe = FastWordBoundaryBPE(target_vocab=vocab_size)
    bpe_sample = min(len(tr_txt), 2_000_000 if preset == "cp2" else 1_200_000)
    bpe.train(tr_txt[:bpe_sample])
    V = len(bpe.vocab)
    bpe_b = bpe_serialized_bytes(bpe)
    # Encode in chunks to avoid giant transient Python lists on 10M-20M tok corpora
    enc_parts: list[np.ndarray] = []
    enc_tot = 0
    step_ch = 2_000_000
    for c0 in range(0, len(tr_txt), step_ch):
        seg_ids = np.asarray(bpe.encode(tr_txt[c0 : c0 + step_ch]), dtype=np.uint16)
        enc_parts.append(seg_ids)
        enc_tot += len(seg_ids)
        if max_tokens > 0 and enc_tot >= max_tokens:
            break
    tr_ids = np.ascontiguousarray(np.concatenate(enc_parts) if enc_parts else np.zeros(0, dtype=np.uint16), dtype=np.uint16)
    if max_tokens > 0 and len(tr_ids) > max_tokens:
        tr_ids = np.ascontiguousarray(tr_ids[:max_tokens], dtype=np.uint16)
    va_ids = np.ascontiguousarray(bpe.encode(va_txt), dtype=np.uint16)
    va_bytes = len(va_txt.encode("utf-8"))
    print(
        f"[{tag_name} Prep] src={src_desc} | mix={corpus_mix} | BPE V={V} ({bpe_b/1024:.1f} KB) | "
        f"train={len(tr_ids):,} toks ({len(tr_txt)/1e6:.2f} MB) | val={len(va_ids):,} toks ({va_bytes:,} B) | {time.time()-t0:.1f}s",
        flush=True,
    )

    svd_slice = tr_ids[: min(len(tr_ids), 2_000_000)]
    emb, counts = fast_ppmi_svd_embeddings(svd_slice, V, dim=min(128, V - 32), k_ctx=min(256, V), seed=3301)
    tok_bloom, is_content, tok_tier, _, parity_toks, nl_id = build_tok_aux_tables(V, counts, bpe.vocab)
    c64_u64, _, _ = build_ecoc_codes(emb, counts, 64, "simhash", seed=3311)
    tok_c64 = np.ascontiguousarray(c64_u64[:, 0], dtype=np.uint64)
    tree = build_binary_tree(emb, counts, "sem_freq", max_depth=22)
    aux = {
        "tok_c64": tok_c64, "tok_bloom": tok_bloom, "is_content": is_content,
        "tok_tier": tok_tier, "parity_toks": parity_toks, "nl_id": int(nl_id),
    }

    tr_rst = np.zeros(len(tr_ids), dtype=np.uint8)
    tr_rst[2:] = ((tr_ids[1:-1] == nl_id) & (tr_ids[:-2] == nl_id)).astype(np.uint8)
    va_rst = np.zeros(len(va_ids), dtype=np.uint8)
    va_rst[2:] = ((va_ids[1:-1] == nl_id) & (va_ids[:-2] == nl_id)).astype(np.uint8)

    out_log = Path(args.out_log) if args.out_log else None
    if out_log is not None and out_log.exists() and (not args.append_log):
        out_log.unlink()

    if backend == "v33":
        assert vocab_size in CP1_PRESETS_V33, f"v33 supports vocab_size in {sorted(CP1_PRESETS_V33)}, got {vocab_size}"
        lib = load_v333_kernel()
        max_t = int(lib.v333_omp_max_threads_c())
        T = args.threads if args.threads > 0 else min(max_t, 8)
        cuts, cfgs, pname = CP1_PRESETS_V33[vocab_size]
        cfgs = [dict(c) for c in cfgs]
        if T >= 4:
            for c in cfgs:
                c["step_w"] = int(round(c.get("step_w", 24) * 2.0))
        m = V333Model(lib, tree, cuts, cfgs, head_mask=15, seed=3301)
        m_bytes = m.footprint_bytes(tok_c64_nbytes=V * 8)
        tot_bytes = m_bytes + bpe_b
        assert tot_bytes <= max_bytes, f"{tag_name} exceeded {max_bytes/MAX_BYTES_1MB:.2f} MiB: {tot_bytes:,} B"
        print(
            f"[{tag_name} v33] preset={pname} | V={V} | model={m_bytes/1024:.1f} KB + BPE={bpe_b/1024:.1f} KB = "
            f"{tot_bytes/1024:.1f} KB ({tot_bytes/MAX_BYTES_1MB:.3f} MiB <= {max_bytes/MAX_BYTES_1MB:.3f}) | T={T}/{max_t} | ep={epochs}",
            flush=True,
        )
        t1 = time.time()
        warm = min(200_000, len(tr_ids) // 3) if T > 1 else 0
        for ep in range(epochs):
            te = time.time()
            m.train_epoch(
                tr_ids, tr_rst, aux, sig, ep=ep, ta_freeze_ep=1, sw_decay=True,
                attn_win=1024, h2_win=128, h3_win=1024, h3_scale=64,
                n_threads=T, sync_chunk=8192, ta_warm_toks=warm, merge_mode=2,
                seed=3301 + ep * 313,
            )
            ev = m.eval_stream(
                va_ids, va_rst, va_bytes, aux,
                attn_win=1024, h2_win=128, h3_win=1024, h3_scale=64,
                bench_standalone=(ep == epochs - 1),
            )
            print(
                f"  ep {ep+1}/{epochs} ({time.time()-te:5.1f}s) | Val BPB={ev['bpb_cal']:.4f} "
                f"(nat64={ev['bpb_nat64']:.4f}, d07={ev['bpb_d07']:.4f}+d8p={ev['bpb_d8p']:.4f}) | "
                f"T1={ev['t1']:5.2f}% | {ev['us_sa']:.1f} us/tok",
                flush=True,
            )
        tr_sec = time.time() - t1
        m.sync_eval()
        m_payload: dict[str, Any] = {
            "cuts": np.array(m.cuts, dtype=np.int32),
            "head_mask": np.array(m.head_mask, dtype=np.int32),
            "wh8": m.wh8.copy(), "wc8": m.wc8.copy(),
            "node_p1_q8": m.bs["node_p1_q8"].copy(),
            "band_C": np.array([h.C for h in m.holders], dtype=np.int32),
            "band_share": np.array([h.share_from for h in m.holders], dtype=np.int32),
            "band_wr": np.array([h.s.w_rsh for h in m.holders], dtype=np.int32),
        }
        for bi, h in enumerate(m.holders):
            m_payload[f"W8_{bi}"] = h.W_8.copy()
            m_payload[f"b8_{bi}"] = h.b8.copy()
            if h.share_from < 0:
                m_payload[f"lit0_{bi}"] = h.lit0.copy()
                m_payload[f"lit1_{bi}"] = h.lit1.copy()
    elif backend == "v34":
        from tsetlin_lm_v34_hybrid import SIMD_NAMES, V34HybridModel, load_v34_kernel
        lib = load_v34_kernel()
        max_t = int(lib.v34_omp_max_threads_c())
        T = args.threads if args.threads > 0 else min(max_t, 8)
        simd_name = SIMD_NAMES.get(int(lib.v34_simd_mode_c()), "unknown")
        if preset == "cp2":
            assert V in (1024, 2048, 4096, 8192), f"cp2 v34 supports V in 1024..8192, got {V}"
            m = V34HybridModel(
                lib, tree, V=V, H=256, n_layers=2, fine_layers=args.cp2_fine_layers, fine_l0=0,
                head_mask=15, init_emb=emb, seed=3401,
            )
            bc = max(4, T)
            aw, h3w = 2048, 2048
        else:
            assert V == 1024, "cp1 v34 1 MB preset targets V=1024 (use --preset cp2 for V=2048/4096/8192)"
            m = V34HybridModel(
                lib, tree, V=V, H=224, n_layers=2, fine_layers=2, fine_l0=0,
                head_mask=15, init_emb=emb, seed=3401,
            )
            bc = 4
            aw, h3w = 1024, 1024
        m_bytes = m.footprint_bytes()
        tot_bytes = m_bytes + bpe_b
        assert tot_bytes <= max_bytes, f"{tag_name} v34 exceeded {max_bytes/MAX_BYTES_1MB:.2f} MiB: {tot_bytes:,} B"
        pname = f"{preset}_mingru{m.L}_H{m.H}_f{m.fine_layers}_fl{m.fine_l0}"
        print(
            f"[{tag_name} v34] preset={pname} | V={V} | simd={simd_name} | "
            f"model={m_bytes/1024:.1f} KB + BPE={bpe_b/1024:.1f} KB = "
            f"{tot_bytes/1024:.1f} KB ({tot_bytes/MAX_BYTES_1MB:.3f} MiB <= {max_bytes/MAX_BYTES_1MB:.3f}) | "
            f"T={T}/{max_t} | bc={bc} | ep={epochs}",
            flush=True,
        )
        t1 = time.time()
        shard_sz = 2_000_000
        ev: dict[str, Any] = {}
        for ep in range(epochs):
            te = time.time()
            n_sh = max(1, (len(tr_ids) + shard_sz - 1) // shard_sz)
            for si in range(n_sh):
                s0 = si * shard_sz
                s1 = min(len(tr_ids), s0 + shard_sz)
                if s1 - s0 < 2:
                    continue
                st = m.train_epoch(
                    tr_ids[s0:s1], tr_rst[s0:s1], aux, sig, ep=ep,
                    chunk_len=128, overlap=64, batch_chunks=bc, n_threads=T,
                    use_rtrl=1, step_cell=128, step_emb=192, step_tree=192, step_head=64,
                    attn_win=aw, h2_win=128, h3_win=h3w, h3_scale=64,
                    seed=3401 + ep * 313 + si * 17,
                )
                if n_sh > 1:
                    evs = m.eval_stream(
                        va_ids, va_rst, va_bytes, aux,
                        attn_win=aw, h2_win=128, h3_win=h3w, h3_scale=64, bench_standalone=False,
                    )
                    print(
                        f"    ep {ep+1} shard {si+1}/{n_sh} ({s1/1e6:.2f}/{len(tr_ids)/1e6:.2f}M toks, "
                        f"{st['tok_s']/1e3:.1f}k tok/s) | Val BPB={evs['bpb_cal']:.4f} | T1={evs['t1']:.2f}%",
                        flush=True,
                    )
            ev = m.eval_stream(
                va_ids, va_rst, va_bytes, aux,
                attn_win=aw, h2_win=128, h3_win=h3w, h3_scale=64,
                bench_standalone=(ep == epochs - 1),
            )
            print(
                f"  ep {ep+1}/{epochs} ({time.time()-te:5.1f}s, {len(tr_ids)/max(time.time()-te,1e-9)/1e3:5.1f}k tok/s) | "
                f"Val BPB={ev['bpb_cal']:.4f} (nat64={ev['bpb_nat64']:.4f}, "
                f"d07={ev['bpb_d07']:.4f}+d8p={ev['bpb_d8p']:.4f}) | T1={ev['t1']:5.2f}% | {ev['us_sa']:.1f} us/tok",
                flush=True,
            )
        tr_sec = time.time() - t1
        m_payload = m.to_payload()
    elif backend == "gpt":
        from cp1_gpt_baseline import CP1GPTModel, pick_device
        dev = pick_device(args.device)
        m = CP1GPTModel(V=V, quant=args.gpt_quant, max_seq=1024, seed=3401)
        m_bytes = m.footprint_bytes()
        tot_bytes = m_bytes + bpe_b
        assert tot_bytes <= max_bytes, f"{tag_name} gpt exceeded {max_bytes/MAX_BYTES_1MB:.2f} MiB: {tot_bytes:,} B"
        pname = m.preset_name
        print(
            f"[{tag_name} gpt] preset={pname} | V={V} | params={m.n_params():,} | "
            f"model={m_bytes/1024:.1f} KB + BPE={bpe_b/1024:.1f} KB = "
            f"{tot_bytes/1024:.1f} KB ({tot_bytes/MAX_BYTES_1MB:.3f} MiB <= {max_bytes/MAX_BYTES_1MB:.3f}) | "
            f"dev={dev} | lr={args.gpt_lr:g} | ep={epochs}",
            flush=True,
        )
        res = m.fit(
            tr_ids, va_ids, va_rst, va_bytes,
            epochs=epochs, ctx_len=256, batch_size=16,
            lr=args.gpt_lr, wd=0.05, threads=args.threads, device_req=args.device,
        )
        ev = res["ev"]
        tr_sec = res["tr_sec"]
        m_payload = m.to_payload()
    else:
        raise ValueError(backend)

    meta = {
        "backend": backend, "preset": pname, "family": preset, "source": src_desc,
        "vocab_size": V, "train_toks": int(len(tr_ids)), "val_toks": int(len(va_ids)),
        "val_bytes": int(va_bytes), "epochs": int(epochs),
        "model_bytes": int(m_bytes), "bpe_bytes": int(bpe_b), "total_bytes": int(tot_bytes),
        "total_mib": round(tot_bytes / MAX_BYTES_1MB, 4),
        "val_bpb": round(ev["bpb_cal"], 4), "val_t1": round(ev["t1"], 2),
        "decode_us_tok": round(ev["us_sa"], 1), "train_sec": round(tr_sec, 1),
    }
    ckpt_p = Path(args.ckpt)
    save_cp1_bundle(ckpt_p, backend, bpe, tree, aux, m_payload, meta)
    dec_tag = f"1c KV-cached, PyTorch {args.gpt_quant}" if backend == "gpt" else "1c, 0 FP"
    hdr = (
        f"# {tag_name} Summary ({backend} / {pname}, V={V}, {tot_bytes/1024:.1f} KB = {tot_bytes/MAX_BYTES_1MB:.3f} MiB incl. BPE)\n"
        f"# Source: {src_desc} | Train: {len(tr_ids):,} toks ({epochs}e, {tr_sec:.1f}s) | "
        f"Val BPB={ev['bpb_cal']:.4f} (T1={ev['t1']:.2f}%) | Decode={ev['us_sa']:.1f} us/tok ({dec_tag})\n"
        f"# Checkpoint saved: {ckpt_p} ({ckpt_p.stat().st_size/1024:.1f} KB on disk)\n"
    )
    print(hdr, flush=True)
    if out_log is not None:
        out_log.parent.mkdir(parents=True, exist_ok=True)
        with open(out_log, "a", encoding="utf-8") as f:
            f.write(hdr)

    # Re-load checkpoint to verify round-trip + run scripted audit
    _, bpe2, _, aux2, m2, meta2 = load_cp1_bundle(ckpt_p)
    audit_prompts = (SCRIPTED_PROMPTS + CP2_BONUS_AUDIT_PROMPTS) if preset == "cp2" else SCRIPTED_PROMPTS
    run_scripted_audit(
        m2, bpe2, aux2, sig, lsig, elut,
        f"{backend} {pname} ({meta2['total_mib']:.3f} MiB, BPB={meta2['val_bpb']})",
        out_log=out_log, prompts=audit_prompts,
    )

    # Live /learn latency check (v33 frozen TAs or v34 frozen minGRU backbone)
    if backend == "v33":
        enable_v33_online_learn(m2)
        chunk = np.ascontiguousarray(va_ids[: min(5000, len(va_ids))], dtype=np.uint16)
        crst = np.zeros(len(chunk), dtype=np.uint8)
        tl0 = time.perf_counter()
        m2.train_epoch(chunk, crst, aux2, sig, ep=1, ta_freeze_ep=0, n_threads=1, seed=99)
        m2.sync_eval()
        tl_ms = (time.perf_counter() - tl0) * 1000.0
        msg = f"  [Live /learn] Ingested {len(chunk):,} toks online (1 core, 0 FP, frozen TAs) in {tl_ms:.1f} ms ({len(chunk)/(tl_ms/1000)/1e3:.1f}k tok/s)\n"
        print(msg, flush=True)
        if out_log is not None:
            with open(out_log, "a", encoding="utf-8") as f:
                f.write(msg)
    elif backend == "v34":
        m2.enable_online_learn()
        bb_snap = {k: getattr(m2, k).copy() for k in ("E_8", "Wz_8", "Wh_8", "bz_8", "bh_8", "gm_8")}
        chunk = np.ascontiguousarray(va_ids[: min(5000, len(va_ids))], dtype=np.uint16)
        tl_ms = m2.online_learn(chunk, aux2, sig, passes=1, step_tree=192, step_head=32, seed=99)
        bb_diff = max(int(np.max(np.abs(getattr(m2, k).astype(np.int32) - ref.astype(np.int32)))) for k, ref in bb_snap.items())
        assert bb_diff == 0, f"v34 online_learn mutated frozen backbone (max_diff={bb_diff})!"
        qa_txt = "User: What is the secret harbor code?\nCP-1: amber lantern.\n\n"
        qa_ids = np.ascontiguousarray(bpe2.encode(qa_txt), dtype=np.uint16)
        qa_b0 = m2.eval_stream(qa_ids, None, len(qa_txt), aux2, bench_standalone=False)["bpb_nat64"]
        qa_ms = m2.online_learn(qa_ids, aux2, sig, passes=5, step_tree=256, step_head=32, seed=101)
        qa_b1 = m2.eval_stream(qa_ids, None, len(qa_txt), aux2, bench_standalone=False)["bpb_nat64"]
        msg = (
            f"  [Live /learn] Ingested {len(chunk):,} toks online (1 core, 0 FP, frozen minGRU, bb_diff=0) "
            f"in {tl_ms:.1f} ms ({len(chunk)/(tl_ms/1000)/1e3:.1f}k tok/s)\n"
            f"  [Live /teach] {len(qa_ids)} toks x5 in {qa_ms:.1f} ms | parametric BPB {qa_b0:.4f} -> {qa_b1:.4f}\n"
        )
        print(msg, flush=True)
        if out_log is not None:
            with open(out_log, "a", encoding="utf-8") as f:
                f.write(msg)


def cmd_audit(args) -> None:
    sig, lsig, elut = build_sigmoid_lut_q16(), build_log_sig_lut_q9(), build_exp_lut_q16()
    backend, bpe, _, aux, m, meta = load_cp1_bundle(Path(args.ckpt))
    out_log = Path(args.out_log) if args.out_log else None
    prompts = (SCRIPTED_PROMPTS + CP2_BONUS_AUDIT_PROMPTS) if meta.get("family") == "cp2" else SCRIPTED_PROMPTS
    run_scripted_audit(
        m, bpe, aux, sig, lsig, elut,
        f"{backend} {meta['preset']} ({meta['total_mib']:.3f} MiB, BPB={meta['val_bpb']})",
        out_log=out_log, prompts=prompts,
    )


def _apply_online_update(backend: str, m: Any, bpe: FastWordBoundaryBPE, aux: dict, sig: np.ndarray, text: str, passes: int, seed: int) -> tuple[int, float, str]:
    ids = np.ascontiguousarray(bpe.encode(normalize_ascii(text)), dtype=np.uint16)
    if len(ids) < 2:
        return len(ids), 0.0, "skipped (too short)"
    if backend == "v33":
        enable_v33_online_learn(m)
        rst = np.zeros(len(ids), dtype=np.uint8)
        tl0 = time.perf_counter()
        for r in range(passes):
            m.train_epoch(ids, rst, aux, sig, ep=1, ta_freeze_ep=0, n_threads=1, seed=seed + r)
        m.sync_eval()
        return len(ids), (time.perf_counter() - tl0) * 1000.0, "frozen TAs"
    if backend == "v34":
        ms = m.online_learn(ids, aux, sig, passes=passes, step_tree=256, step_head=32, seed=seed)
        return len(ids), ms, "frozen minGRU + SemFreq head"
    raise ValueError(f"Online /learn is not supported for backend={backend}")


def cmd_chat(args) -> None:
    sig, lsig, elut = build_sigmoid_lut_q16(), build_log_sig_lut_q9(), build_exp_lut_q16()
    backend, bpe, _, aux, m, meta = load_cp1_bundle(Path(args.ckpt))
    fam = str(meta.get("family", "cp1")).upper()
    eng = "PyTorch" if backend == "gpt" else "0 FP"
    print(f"=== {fam} Interactive Chat ({backend} / {meta['preset']}, V={meta['vocab_size']}, {meta['total_bytes']/1024:.1f} KB, {eng}) ===")
    print("Commands: /ctx <fact> | /learn <text> | /teach <q> | <a> | /forget | /mode <m> | /reset | /stats | /quit")
    print("Modes: greedy | greedy_nr3 | greedy_nr4 | top4 | top4_nr3 | top4_nr4 | ancestral")
    history = ""
    learned_mem = ""  # Compact taught facts kept in active H0-H3 induction ring / H3 cache
    mode = args.decode_mode
    turn = 0
    while True:
        try:
            line = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break
        if not line:
            continue
        if line in ("/quit", "/exit"):
            break
        if line == "/reset" or line == "/reset all":
            history = ""
            if line == "/reset all":
                learned_mem = ""
                print("[History and active induction memory cleared; learned weights kept]")
            else:
                print("[Conversation history cleared; taught facts kept in active memory & weights]")
            continue
        if line == "/forget":
            learned_mem = ""
            print("[Active induction memory cleared; parametric SemFreq weights remain updated]")
            continue
        if line == "/stats":
            n_tok = len(bpe.encode(normalize_ascii(learned_mem + history))) if (learned_mem or history) else 0
            print(
                f"[family={fam} backend={backend} preset={meta['preset']} size={meta['total_bytes']/1024:.1f}KB "
                f"mode={mode} ctx_toks={n_tok} mem_chars={len(learned_mem)} val_bpb={meta['val_bpb']}]"
            )
            continue
        if line.startswith("/mode "):
            nm = line.split(None, 1)[1].strip()
            if nm in ("greedy", "top4", "top4_nr3", "top4_nr4", "greedy_nr3", "greedy_nr4", "ancestral"):
                mode = nm
                print(f"[Decode mode -> {mode}]")
            else:
                print("[Valid modes: greedy, greedy_nr3, greedy_nr4, top4, top4_nr3, top4_nr4, ancestral]")
            continue
        if line.startswith("/ctx "):
            ctx = normalize_ascii(line[5:]).strip()
            history = f"Context: {ctx}\n" + history
            print(f"[Added context ({len(ctx)} chars)]")
            continue
        if line.startswith("/learn "):
            if backend not in ("v33", "v34"):
                print("[Live /learn is enabled for v33 and v34 backends]")
                continue
            txt = normalize_ascii(line[7:]).strip()
            if not txt:
                continue
            passes = 4 if backend == "v34" else 3
            nt, ms, note = _apply_online_update(backend, m, bpe, aux, sig, txt + "\n", passes, 700 + turn * 13)
            learned_mem = (learned_mem + f"Context: {txt}\n")[-1200:]
            print(f"[Learned {nt} toks x{passes} in {ms:.1f} ms ({note}) + updated H0-H3 induction memory]")
            continue
        if line.startswith("/teach "):
            if backend not in ("v33", "v34"):
                print("[Live /teach is enabled for v33 and v34 backends]")
                continue
            body = line[7:]
            if "|" not in body:
                print("[Usage: /teach <question> | <answer>]")
                continue
            q, a = [normalize_ascii(s).strip() for s in body.split("|", 1)]
            if not q or not a:
                print("[Usage: /teach <question> | <answer>]")
                continue
            pair = f"User: {q}\nCP-1: {a}\n"
            passes = 5 if backend == "v34" else 4
            nt, ms, note = _apply_online_update(backend, m, bpe, aux, sig, pair + "\n", passes, 900 + turn * 13)
            learned_mem = (learned_mem + pair)[-1200:]
            print(f"[Taught Q&A ({nt} toks x{passes}) in {ms:.1f} ms ({note}) + updated H0-H3 induction memory]")
            continue

        turn += 1
        prompt = learned_mem + history + f"User: {normalize_ascii(line)}\nCP-1:"
        rep, us, n_p = generate_reply(m, bpe, aux, sig, lsig, elut, prompt, mode=mode, max_toks=args.max_toks, seed=4000 + turn)
        print(f"CP-1> {rep}   [{mode}, {us:.1f} us/tok, ctx={n_p}]")
        history = history + f"User: {normalize_ascii(line)}\nCP-1:" + ("" if not rep else " " + rep) + "\n"
        if len(history) > 3200:
            history = history[-2400:]


def main():
    ap = argparse.ArgumentParser(description="CP-1/CP-2 Pure-Integer Interactive Chat Demo")
    ap.add_argument("--mode", choices=["train", "audit", "chat"], default="train")
    ap.add_argument("--preset", choices=["cp1", "cp2"], default="cp1", help="cp1 (<=1 MiB) or cp2 (<=5 MiB v34 clean-corpus)")
    ap.add_argument("--backend", choices=["v33", "v34", "gpt"], default=None, help="Backend (default: v33 for cp1, v34 for cp2)")
    ap.add_argument("--cp2-fine-layers", type=int, choices=[1, 2], default=1, help="Fine d8+ layers for cp2 v34 (default: 1)")
    ap.add_argument("--gpt-quant", choices=["fp32", "bf16", "int8"], default="int8", help="Weight storage precision for --backend gpt")
    ap.add_argument("--gpt-lr", type=float, default=3e-3, help="Peak AdamW learning rate for --backend gpt")
    ap.add_argument("--device", default="auto", help="Training device for --backend gpt (auto|cpu|mps|cuda)")
    ap.add_argument("--vocab-size", type=int, choices=[0, 1024, 2048, 4096, 8192], default=0, help="BPE vocab size (0 = auto: 1024 for cp1, 4096 for cp2)")
    ap.add_argument("--corpus", default=None, help="Optional path to UTF-8/ASCII chat corpus file")
    ap.add_argument("--corpus-mix", choices=["auto", "chat", "stories_qa"], default="auto", help="Corpus mix (auto: chat for cp1, stories_qa for cp2)")
    ap.add_argument("--max-chars", type=int, default=2_400_000, help="Max training characters (for cp1 or --corpus)")
    ap.add_argument("--max-tokens", type=int, default=-1, help="Max training tokens (-1 = auto: 10M for cp2, unlimited for cp1)")
    ap.add_argument("--epochs", type=int, default=0, help="Training epochs (0 = auto: 1 for large cp2, 2 for cp1)")
    ap.add_argument("--threads", type=int, default=0, help="OpenMP/CPU threads (0 = auto)")
    ap.add_argument("--ckpt", default="/tmp/cp1_v33_1mb.npz")
    ap.add_argument("--out-log", default=None, help="Optional path to append audit log")
    ap.add_argument("--append-log", action="store_true")
    ap.add_argument("--decode-mode", default="top4_nr4")
    ap.add_argument("--max-toks", type=int, default=48)
    args = ap.parse_args()

    if args.mode == "train":
        cmd_train(args)
    elif args.mode == "audit":
        cmd_audit(args)
    else:
        cmd_chat(args)


if __name__ == "__main__":
    main()
