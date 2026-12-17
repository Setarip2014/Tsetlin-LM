#!/usr/bin/env python3
"""
v28_scaling/v33_3_fineweb_gate.py

v33.3 Wall #3 Reality Check: FineWeb-Edu 50m -> 250m (16 MB) Scaling Gate on CPU (OpenMP).

Reads the exact cached `v28_data/` BPE-8192 shards (`bpe8192_vocab.pt`, `v28_struct_tables.npz`,
`train_50m.u16`, `train_250m.u16`, `train_1g.u16`), evaluates on the exact disjoint `Val-100KB`
and `Val-500KB` splits, writes `v28_scaling_law_suite.py --mode report`-compatible JSON files
into `--out-dir` (`./v28_results/`), and runs a pure-integer 15x80 live rollout audit on the
saved 250m int8 checkpoint.

Builds a single shared train-only `SemFreq` binary tree + 64-bit SimHash codebook strictly from
the first `<= 12.6M` tokens of `train_50m.u16` (matching `v28_struct_tables.npz`) and caches it
at `<data-dir>/v33_3_semfreq_tree.npz` so `50m -> 250m` (`-> 1g`) share the exact same tree
(no tree-rebuild shift across scales).

Default gate runs BOTH:
  - strict `W=256/256` (no `H3` or with `H3` via `--strict-h3`, matching `v33.1` window)
  - `W=2048/128 + H3(w=2048, sc=64)` (full `v33.2/v33.3` 4-head induction)
on `50m` (`2` epochs) and `250m` (`1` epoch, plus optional `2e` settle via `--epochs-250m 2`)
at `<= 16.00 MB` static int8 footprint (`C2 = 1792–1920`).

Go criterion for `v34` CUDA port (64 MB, 1g):
  - Beat `v30` at `250m` 16 MB (`Val-100KB < 1.7583` / `Val-500KB < 1.7883`)
  - Steep scaling drop `>= -0.040` BPB from `50m -> 250m`
  - Single-core CPU decode `< 25.0 us/tok` (incl. `ctx_push`)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
for p in (str(REPO_ROOT), str(SCRIPT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from tsetlin_lm_v33_binary import (
    build_binary_tree,
    build_ecoc_codes,
    build_sigmoid_lut_q16,
    build_tok_aux_tables,
)
from tsetlin_lm_v33_3 import (
    V333Model,
    build_exp_lut_q16,
    build_log_sig_lut_q9,
    extract_heldout_prompts,
    get_band_preset_v333,
    load_v333_kernel,
    run_rollout_audit_on_model,
)

# Exact locked 16 MB FineWeb-Edu references from README.md & logs/
REFS_16MB = [
    ("v29.1 (95% n-gram)", 15.99, 1.7335, 1.7600, 1.8081, 1.8403, "pruning collapse"),
    ("v30 (2L-Joint RNN)", 15.36, 1.7731, 1.8023, 1.7583, 1.7883, "100.2 us/tok GPU-trained"),
    ("transformer_bf16",   15.94, 1.5342, 1.5594, 1.3957, 1.4295, "baseline"),
]


def _fit_power_law_slope(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 2:
        return None
    lx = np.log(np.asarray(xs, dtype=np.float64))
    ly = np.log(np.asarray(ys, dtype=np.float64))
    slope = float(np.polyfit(lx, ly, 1)[0])
    return -slope


def fast_ppmi_svd_embeddings(
    tr_ids: np.ndarray, V: int, dim: int = 128, k_ctx: int = 512, seed: int = 3301
) -> tuple[np.ndarray, np.ndarray]:
    """Fast bincount-based directional PPMI-SVD embeddings (strictly train-only)."""
    ids = np.asarray(tr_ids, dtype=np.int64)
    counts = np.bincount(ids, minlength=V).astype(np.float64)
    k_ctx = min(k_ctx, V)
    k2 = min(k_ctx // 2, V)
    top_ctx = np.argsort(-counts, kind="stable")[:k_ctx]
    ctx_map = np.full(V, -1, dtype=np.int64)
    ctx_map[top_ctx] = np.arange(k_ctx, dtype=np.int64)

    cols = k_ctx * 2 + k2 * 2
    mat = np.zeros((V, cols), dtype=np.float32)

    def _acc(src, dst, col_off, limit, w):
        dm = ctx_map[dst]
        ok = (dm >= 0) & (dm < limit)
        if ok.any():
            flat = src[ok] * limit + dm[ok]
            bc = np.bincount(flat, minlength=V * limit).reshape(V, limit).astype(np.float32)
            mat[:, col_off : col_off + limit] += bc * np.float32(w)

    _acc(ids[1:], ids[:-1], 0, k_ctx, 1.0)
    _acc(ids[:-1], ids[1:], k_ctx, k_ctx, 1.0)
    _acc(ids[2:], ids[:-2], k_ctx * 2, k2, 0.5)
    _acc(ids[:-2], ids[2:], k_ctx * 2 + k2, k2, 0.5)

    tot = float(mat.sum()) + 1e-8
    row_s = mat.sum(axis=1, keepdims=True) + 1e-8
    col_s = mat.sum(axis=0, keepdims=True) + 1e-8
    pmi = np.log((mat * tot) / (row_s * col_s) + 1e-12)
    ppmi = np.maximum(pmi, 0.0).astype(np.float32)

    # Randomized SVD via torch (no scipy required, fast on CPU, deterministic seed)
    torch.manual_seed(seed)
    X = torch.from_numpy(ppmi)
    q = min(dim + 24, min(X.shape) - 1)
    U, S, _ = torch.svd_lowrank(X, q=q, niter=3, M=None)
    U = U[:, :dim]
    S = S[:dim].clamp_min(1e-8)
    for j in range(U.shape[1]):
        if float(U[int(torch.argmax(U[:, j].abs())), j]) < 0:
            U[:, j] = -U[:, j]
    emb = (U * torch.sqrt(S)[None, :]).numpy().astype(np.float32)
    nrm = np.linalg.norm(emb, axis=1, keepdims=True)
    emb = emb / np.maximum(nrm, 1e-8)
    return emb, counts


def load_or_build_v333_env(data_dir: Path, max_tree_toks: int = 12_600_000, force_rebuild: bool = False) -> dict[str, Any]:
    bpe_path = data_dir / "bpe8192_vocab.pt"
    assert bpe_path.exists(), f"Missing {bpe_path}. Run v28_scaling_law_suite.py --mode prepare_corpus first."
    d_bpe = torch.load(bpe_path, weights_only=False)
    vocab = d_bpe["vocab"]
    V = len(vocab)
    val_100k = np.ascontiguousarray(d_bpe["val_100k_ids"], dtype=np.uint16)
    val_100k_bytes = int(d_bpe["val_100k_bytes"])
    val_500k = np.ascontiguousarray(d_bpe["val_500k_ids"], dtype=np.uint16)
    val_500k_bytes = int(d_bpe["val_500k_bytes"])

    cls_tok = None
    is_glue = None
    st_path = data_dir / "v28_struct_tables.npz"
    if st_path.exists():
        st = np.load(st_path)
        if "tok_to_cls" in st:
            cls_tok = np.ascontiguousarray(st["tok_to_cls"], dtype=np.uint8)
        if "is_glue" in st:
            is_glue = np.ascontiguousarray(st["is_glue"], dtype=np.uint8)

    cache_path = data_dir / "v33_3_semfreq_tree.npz"
    if cache_path.exists() and not force_rebuild:
        z = np.load(cache_path, allow_pickle=False)
        tree = {
            "kind": "sem_freq", "V": int(z["V"]), "n_nodes": int(z["n_nodes"]), "MD": int(z["MD"]),
            "avg_len": float(z["avg_len"]),
            "child_l": np.ascontiguousarray(z["child_l"], dtype=np.int32),
            "child_r": np.ascontiguousarray(z["child_r"], dtype=np.int32),
            "path_len": np.ascontiguousarray(z["path_len"], dtype=np.uint8),
            "path_nodes": np.ascontiguousarray(z["path_nodes"], dtype=np.int32),
            "path_bits": np.ascontiguousarray(z["path_bits"], dtype=np.uint8),
            "bias_init_q6": np.ascontiguousarray(z["bias_init_q6"], dtype=np.int32),
        }
        aux = {
            "tok_c64": np.ascontiguousarray(z["tok_c64"], dtype=np.uint64),
            "tok_bloom": np.ascontiguousarray(z["tok_bloom"], dtype=np.uint16),
            "is_content": np.ascontiguousarray(z["is_content"], dtype=np.uint8),
            "tok_tier": np.ascontiguousarray(z["tok_tier"], dtype=np.uint8),
            "parity_toks": np.ascontiguousarray(z["parity_toks"], dtype=np.uint16),
            "nl_id": int(z["nl_id"]),
        }
        print(f"  [Tree Cache] Loaded {cache_path} (n_nodes={tree['n_nodes']}, MD={tree['MD']}, avg_b={tree['avg_len']:.2f})", flush=True)
    else:
        base_path = data_dir / "train_50m.u16"
        assert base_path.exists(), f"Missing {base_path}"
        base_ids = np.fromfile(base_path, dtype=np.uint16)[:max_tree_toks]
        t0 = time.time()
        print(f"  [Tree Build] Building train-only PPMI-SVD + SemFreq tree on {len(base_ids):,} toks...", flush=True)
        emb, counts = fast_ppmi_svd_embeddings(base_ids, V, dim=128, k_ctx=512, seed=3301)
        tok_bloom, is_content, tok_tier, _tok_rank, parity_toks, nl_id = build_tok_aux_tables(V, counts, vocab)
        c64_u64, _, c64_info = build_ecoc_codes(emb, counts, 64, "simhash", seed=3311)
        tok_c64 = np.ascontiguousarray(c64_u64[:, 0], dtype=np.uint64)
        tree = build_binary_tree(emb, counts, "sem_freq", max_depth=22)
        np.savez(
            cache_path,
            V=np.array(tree["V"], dtype=np.int32),
            n_nodes=np.array(tree["n_nodes"], dtype=np.int32),
            MD=np.array(tree["MD"], dtype=np.int32),
            avg_len=np.array(tree["avg_len"], dtype=np.float64),
            child_l=tree["child_l"], child_r=tree["child_r"],
            path_len=tree["path_len"], path_nodes=tree["path_nodes"],
            path_bits=tree["path_bits"], bias_init_q6=tree["bias_init_q6"],
            tok_c64=tok_c64, tok_bloom=tok_bloom, is_content=is_content,
            tok_tier=tok_tier, parity_toks=parity_toks, nl_id=np.array(nl_id, dtype=np.int32),
        )
        aux = {
            "tok_c64": tok_c64, "tok_bloom": tok_bloom, "is_content": is_content,
            "tok_tier": tok_tier, "parity_toks": parity_toks, "nl_id": int(nl_id),
        }
        print(
            f"  [Tree Build] Done in {time.time()-t0:.1f}s | seen={int((counts>0).sum())}/{V} | "
            f"MD={tree['MD']} avg_b={tree['avg_len']:.2f} | c64 p1={c64_info['p1_mean']:.3f} flips={c64_info['dedup_flips']}",
            flush=True,
        )

    if is_glue is None:
        is_glue = (1 - aux["is_content"]).astype(np.uint8)

    return {
        "V": V, "vocab": vocab, "tree": tree, "aux": aux,
        "val_100k": val_100k, "val_100k_bytes": val_100k_bytes,
        "val_500k": val_500k, "val_500k_bytes": val_500k_bytes,
        "cls_tok": cls_tok, "is_glue": is_glue,
    }


def make_reset_flags(ids: np.ndarray, nl_id: int, doc_reset: bool) -> np.ndarray:
    rst = np.zeros(len(ids), dtype=np.uint8)
    if doc_reset and len(ids) >= 3:
        rst[2:] = ((ids[1:-1] == nl_id) & (ids[:-2] == nl_id)).astype(np.uint8)
    return rst


def run_single(
    lib, env: dict, sig: np.ndarray, data_dir: Path, out_dir: Path,
    tag: str, preset: str, scale: str, epochs: int,
    attn_win: int, h2_win: int, head_mask: int, h3_win: int, h3_scale: int,
    n_threads: int, sync_chunk: int, ta_warm_toks: int, merge_mode: int, sw_mult: float,
    doc_reset: bool, save_ckpt: bool, resume: bool, seed: int = 3301,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{tag}_{scale}_16mb.json"
    ckpt_dir = out_dir / "v33_3_ckpts"
    ckpt_path = ckpt_dir / f"{tag}_{scale}_16mb_int8.npz" if save_ckpt else None

    if resume and out_file.exists() and (ckpt_path is None or ckpt_path.exists()):
        prev = json.loads(out_file.read_text())
        print(
            f"  [Resume] {out_file.name}: {prev['actual_mb']:.2f} MB | "
            f"Val-100K={prev['val_100k_bpb']:.4f} (T1={prev['val_100k_top1']:.2f}%) | "
            f"Val-500K={prev['val_500k_bpb']:.4f} | {prev['decode_us_tok']:.1f} us/tok | tr={prev['train_sec']:.1f}s",
            flush=True,
        )
        return prev

    shard_path = data_dir / f"train_{scale}.u16"
    assert shard_path.exists(), f"Missing {shard_path}"
    tr_ids = np.ascontiguousarray(np.fromfile(shard_path, dtype=np.uint16))
    aux = env["aux"]
    tr_rst = make_reset_flags(tr_ids, aux["nl_id"], doc_reset=doc_reset)
    v100_rst = make_reset_flags(env["val_100k"], aux["nl_id"], doc_reset=doc_reset)
    v500_rst = make_reset_flags(env["val_500k"], aux["nl_id"], doc_reset=doc_reset)

    cuts, cfgs = get_band_preset_v333(preset)
    for cfg in cfgs:
        cfg["step_w"] = max(4, int(round(cfg.get("step_w", 24) * sw_mult)))
    m = V333Model(lib, env["tree"], cuts, cfgs, head_mask=head_mask, seed=seed)
    actual_mb = m.footprint_mb(aux["tok_c64"].nbytes)
    assert actual_mb <= 16.00, f"Preset {preset} exceeds 16.00 MB cap ({actual_mb:.2f} MB)!"

    print(
        f"\n  >>> [{tag} | {scale} | {actual_mb:.2f}/16 MB | preset={preset} | "
        f"W={attn_win}/{h2_win} hm={head_mask} H3=w{h3_win}/sc{h3_scale} | "
        f"ep={epochs} T={n_threads} chunk={sync_chunk} warm={ta_warm_toks:,} mm={merge_mode} sw={sw_mult:.1f} | "
        f"N={len(tr_ids):,} toks | rst={int(tr_rst.sum())}]",
        flush=True,
    )

    t0 = time.time()
    ep_curve = []
    for ep in range(epochs):
        te0 = time.time()
        m.train_epoch(
            tr_ids, tr_rst, aux, sig, ep=ep, ta_freeze_ep=1, sw_decay=True,
            step_copy=48, attn_win=attn_win, h2_win=h2_win,
            h3_win=h3_win, h3_scale=h3_scale,
            n_threads=n_threads, sync_chunk=sync_chunk, ta_warm_toks=ta_warm_toks,
            merge_mode=merge_mode, seed=seed + ep * 313,
        )
        ep_s = time.time() - te0
        tps = len(tr_ids) / max(1e-6, ep_s) / 1e3
        ev100 = m.eval_stream(
            env["val_100k"], v100_rst, env["val_100k_bytes"], aux,
            attn_win=attn_win, h2_win=h2_win, h3_win=h3_win, h3_scale=h3_scale,
            bench_standalone=(ep == epochs - 1),
        )
        print(
            f"    ep {ep+1}/{epochs} ({ep_s:6.1f}s, {tps:6.1f}k tok/s) | "
            f"Val-100K={ev100['bpb_cal']:.4f} (nat64={ev100['bpb_nat64']:.4f}, "
            f"d07={ev100['bpb_d07']:.4f}+d8p={ev100['bpb_d8p']:.4f}, T1={ev100['t1']:.2f}%)",
            flush=True,
        )
        ep_curve.append({
            "epoch": ep + 1, "toks_seen": int((ep + 1) * len(tr_ids)),
            "val_100k_bpb": round(ev100["bpb_cal"], 4), "val_100k_top1": round(ev100["t1"], 2),
            "ep_sec": round(ep_s, 1),
        })

    train_sec = time.time() - t0
    ev500 = m.eval_stream(
        env["val_500k"], v500_rst, env["val_500k_bytes"], aux,
        attn_win=attn_win, h2_win=h2_win, h3_win=h3_win, h3_scale=h3_scale,
        bench_standalone=True,
    )
    us_dec = min(ev100["us_sa"], ev500["us_sa"])
    tstr = f"{us_dec:.1f} us/tok ({ev500['us_ctx']:.1f}+{ev500['us_cl']:.1f}+{ev500['us_wk']:.1f}+{ev500['us_ps']:.1f})"
    print(
        f"  [{tag} {scale} | {actual_mb:5.2f}/16 MB] Val-100KB={ev100['bpb_cal']:.4f} (T1={ev100['t1']:.2f}%) | "
        f"Val-500KB={ev500['bpb_cal']:.4f} (nat64={ev500['bpb_nat64']:.4f}, T1={ev500['t1']:.2f}%) | "
        f"{tstr} | tr={train_sec:.1f}s | {m.gate_summary()}",
        flush=True,
    )

    res: dict[str, Any] = {
        "model": tag,
        "budget_mb": 16,
        "scale": scale,
        "preset": preset,
        "train_tokens": int(len(tr_ids)),
        "epochs": int(epochs),
        "actual_mb": round(actual_mb, 3),
        "quant": "int8",
        "attn_win": int(attn_win),
        "h2_win": int(h2_win),
        "head_mask": int(head_mask),
        "h3_win": int(h3_win),
        "h3_scale": int(h3_scale),
        "n_threads": int(n_threads),
        "sync_chunk": int(sync_chunk),
        "ta_warm_toks": int(ta_warm_toks),
        "merge_mode": int(merge_mode),
        "sw_mult": round(float(sw_mult), 2),
        "doc_reset": bool(doc_reset),
        "val_100k_bpb": round(ev100["bpb_cal"], 4),
        "val_100k_nat64_bpb": round(ev100["bpb_nat64"], 4),
        "val_100k_d07_bpb": round(ev100["bpb_d07"], 4),
        "val_100k_d8p_bpb": round(ev100["bpb_d8p"], 4),
        "val_100k_top1": round(ev100["t1"], 2),
        "val_500k_bpb": round(ev500["bpb_cal"], 4),
        "val_500k_nat64_bpb": round(ev500["bpb_nat64"], 4),
        "val_500k_top1": round(ev500["t1"], 2),
        "decode_us_tok": round(us_dec, 1),
        "train_sec": round(train_sec, 1),
        "gates": m.gate_summary(),
        "ep_curve": ep_curve,
    }
    out_file.write_text(json.dumps(res, indent=2))
    if ckpt_path is not None:
        m.save_int8_ckpt(ckpt_path, res)
        print(f"  [Saved ckpt] {ckpt_path}", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser(description="v33.3 FineWeb-Edu 50m->250m (16 MB) OpenMP Scaling Gate")
    ap.add_argument("--data-dir", default="./v28_data")
    ap.add_argument("--out-dir", default="./v28_results")
    ap.add_argument("--preset", default="3t_6ks_3k_1920", help="<=16 MB preset (e.g. 3t_6ks_3k_1920, 2t_4k_1920, 3t_8ks_4k_1792, 3t_6ks_3k_1920s)")
    ap.add_argument("--scales", default="50m,250m")
    ap.add_argument("--epochs-50m", type=int, default=2)
    ap.add_argument("--epochs-250m", type=int, default=1)
    ap.add_argument("--epochs-1g", type=int, default=1)
    ap.add_argument("--threads", type=int, default=0, help="OpenMP threads (0 = auto, capped at 16 for physical cores)")
    ap.add_argument("--sync-chunk", type=int, default=0, help="Tokens per thread per sync wave (0 = auto: 8192 for T>=12 else 16384)")
    ap.add_argument("--ta-warm-toks", type=int, default=1_500_000)
    ap.add_argument("--merge-mode", type=int, default=2, help="0=fedavg, 1=rsqrt, 2=adaptive hit-scaled, 3=raw sum")
    ap.add_argument("--sw-mult", type=float, default=0.0, help="Step-size multiplier (0 = auto: 2.0 for T>=4, 1.0 otherwise)")
    ap.add_argument("--h3-win", type=int, default=2048)
    ap.add_argument("--h3-scale", type=int, default=64)
    ap.add_argument("--doc-reset", action="store_true", help="Reset state/cache on double-newline boundaries")
    ap.add_argument("--strict-only", action="store_true", help="Run only strict W=256/256")
    ap.add_argument("--full-only", action="store_true", help="Run only W=2048/128 + H3")
    ap.add_argument("--strict-h3", action="store_true", help="Also enable H3 (w=h3-win) on the strict W=256 arm (off by default for strict 256-tok window)")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--skip-rollout", action="store_true")
    ap.add_argument("--rebuild-tree", action="store_true")
    ap.add_argument("--tag-prefix", default="tsetlin_v33_3")
    ap.add_argument("--so-path", default=str(SCRIPT_DIR / "libv33_3_omp.so"))
    args = ap.parse_args()

    lib = load_v333_kernel(Path(args.so_path))
    max_t = int(lib.v333_omp_max_threads_c())
    T = args.threads if args.threads > 0 else min(max_t, 16)
    sync_chunk = args.sync_chunk if args.sync_chunk > 0 else (8192 if T >= 12 else 16384)
    sw_mult = args.sw_mult if args.sw_mult > 0.0 else (2.0 if T >= 4 else 1.0)
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    scales = [s.strip() for s in args.scales.split(",") if s.strip()]
    ep_map = {"50m": args.epochs_50m, "250m": args.epochs_250m, "1g": args.epochs_1g}

    print("=" * 110)
    print(f"[v33.3] FineWeb-Edu 16 MB Scaling Gate (0 n-grams, 0 hashes, 0 FP, 0 BP)")
    print(f"        preset={args.preset} | scales={scales} | threads={T}/{max_t} | chunk={sync_chunk} | "
          f"warm={args.ta_warm_toks:,} | mm={args.merge_mode} | sw_mult={sw_mult:.1f} | doc_reset={args.doc_reset}")
    print("=" * 110, flush=True)

    env = load_or_build_v333_env(data_dir, force_rebuild=args.rebuild_tree)
    sig = build_sigmoid_lut_q16()

    arms = []
    if not args.full_only:
        hm_s = 15 if args.strict_h3 else 7
        suf = "w256_h3" if args.strict_h3 else "w256"
        arms.append((f"{args.tag_prefix}_{suf}", 256, 256, hm_s))
    if not args.strict_only:
        arms.append((f"{args.tag_prefix}_w2048", 2048, 128, 15))

    results: dict[str, dict[str, Any]] = {}
    for tag, aw, h2w, hm in arms:
        results[tag] = {}
        for sc in scales:
            ep = ep_map.get(sc, 1)
            save_ck = (sc == scales[-1])
            results[tag][sc] = run_single(
                lib, env, sig, data_dir, out_dir,
                tag=tag, preset=args.preset, scale=sc, epochs=ep,
                attn_win=aw, h2_win=h2w, head_mask=hm,
                h3_win=args.h3_win if (hm & 8) else 0, h3_scale=args.h3_scale,
                n_threads=T, sync_chunk=sync_chunk, ta_warm_toks=args.ta_warm_toks,
                merge_mode=args.merge_mode, sw_mult=sw_mult, doc_reset=args.doc_reset,
                save_ckpt=save_ck, resume=(not args.no_resume),
            )

    # Summary + Go/No-Go verdict
    print("\n" + "=" * 110)
    print(f"[v33.3] 16 MB FineWeb-Edu Scaling Gate Summary (Val-100KB / Val-500KB)")
    print("=" * 110)
    print(f"{'Model':<28s} | {'Size':>6s} | {'50m 100K/500K':>15s} | {'250m 100K/500K':>15s} | {'d100K':>7s} | {'d500K':>7s} | {'alpha':>7s} | {'Notes'}")
    print("-" * 110)
    for lbl, mb, b50_1, b50_5, b250_1, b250_5, note in REFS_16MB:
        al = _fit_power_law_slope([13_061_180, 63_958_918], [b50_5, b250_5])
        print(
            f"{lbl:<28s} | {mb:5.2f}M | {b50_1:7.4f}/{b50_5:<7.4f} | {b250_1:7.4f}/{b250_5:<7.4f} | "
            f"{b250_1-b50_1:+7.4f} | {b250_5-b50_5:+7.4f} | {al:+7.4f} | {note}"
        )
    for tag, _, _, _ in arms:
        rm = results[tag]
        if "50m" in rm and "250m" in rm:
            r50, r250 = rm["50m"], rm["250m"]
            d100 = r250["val_100k_bpb"] - r50["val_100k_bpb"]
            d500 = r250["val_500k_bpb"] - r50["val_500k_bpb"]
            al = _fit_power_law_slope([r50["train_tokens"], r250["train_tokens"]], [r50["val_500k_bpb"], r250["val_500k_bpb"]])
            ok_bpb = (r250["val_100k_bpb"] < 1.7583)
            ok_slp = (d100 <= -0.040 or d500 <= -0.040)
            ok_spd = (r250["decode_us_tok"] < 25.0)
            verdict = "GO v34 CUDA" if (ok_bpb and ok_slp and ok_spd) else f"NO-GO (bpb={int(ok_bpb)} slp={int(ok_slp)} spd={int(ok_spd)})"
            print(
                f"{tag:<28s} | {r250['actual_mb']:5.2f}M | {r50['val_100k_bpb']:7.4f}/{r50['val_500k_bpb']:<7.4f} | "
                f"{r250['val_100k_bpb']:7.4f}/{r250['val_500k_bpb']:<7.4f} | "
                f"{d100:+7.4f} | {d500:+7.4f} | {al:+7.4f} | {r250['decode_us_tok']:.1f}us -> {verdict}"
            )

    # Optional 15x80 live rollout audit on the final checkpoint
    if not args.skip_rollout:
        lsig = build_log_sig_lut_q9()
        elut = build_exp_lut_q16()
        prompts = extract_heldout_prompts(env["val_500k"], env["vocab"], n_prompts=15, prompt_len=40, start_lo=26_000)
        roll_dir = out_dir / "v33_3_rollouts"
        for tag, aw, h2w, hm in arms:
            sc_last = scales[-1]
            ck = out_dir / "v33_3_ckpts" / f"{tag}_{sc_last}_16mb_int8.npz"
            if ck.exists():
                m_ev, meta = V333Model.load_int8_ckpt(lib, ck, env["tree"])
                out_txt = roll_dir / f"rollouts_{tag}_{sc_last}.txt"
                if out_txt.exists():
                    out_txt.unlink()
                run_rollout_audit_on_model(
                    m_ev, prompts, env["vocab"], env["aux"], env["cls_tok"], env["is_glue"],
                    sig, lsig, elut,
                    label=f"FineWeb-Edu {tag} {sc_last} ({meta['actual_mb']:.2f}MB, Val500={meta['val_500k_bpb']})",
                    gen_len=80, attn_win=aw, h2_win=h2w,
                    h3_win=args.h3_win if (hm & 8) else 0, h3_scale=args.h3_scale,
                    out_txt=out_txt, print_samples=2,
                )


if __name__ == "__main__":
    main()
