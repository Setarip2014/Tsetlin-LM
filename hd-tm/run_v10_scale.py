#!/usr/bin/env python3
"""
run_v10_scale.py — Gate 0 Verifier & Benchmark Driver for hd_tm_v10_scale
(Vocab Scaling V=512/4096/8192 + 3-Tier Factored Leaf Pools + Multi-Core Deterministic Sharded Training)
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path

HD_DIR = Path(__file__).resolve().parent
BIN = HD_DIR / "hd_tm_v10_scale"

FP_SRC_RE = re.compile(r"\b(float|double|exp|log|tanh|sqrt)\b", re.I)
FP_ASM_RE = re.compile(
    r"^(v?(add|sub|mul|div|sqrt|fmadd|fmsub|fnmadd|fnmsub|max|min|comi|ucomi|cvt\w*)(ss|sd|ps|pd)|"
    r"f(ld|st|stp|add|sub|mul|div|com|comp|chs|abs|sqrt|sin|cos|yl2x).*)$"
)


def vocab_paths(V: int) -> dict:
    if V == 512:
        d = HD_DIR / "data"
        meta = json.loads((d / "data_meta.json").read_text(encoding="utf-8"))
        return {
            "train": str(d / "train_bpe512.u16"),
            "val": str(d / "val_bpe512.u16"),
            "tree": str(d / "semfreq_tree.bin"),
            "rank": str(d / "tok_rank.u16"),
            "morph": str(d / "morph_v512.bin"),
            "meta": meta,
        }
    d = HD_DIR / f"data_v{V}"
    meta = json.loads((d / "data_meta.json").read_text(encoding="utf-8"))
    return {
        "train": str(d / f"train_bpe{V}.u16"),
        "val": str(d / f"val_bpe{V}.u16"),
        "tree": str(d / f"semfreq_tree_v{V}.bin"),
        "rank": str(d / f"tok_rank_v{V}.u16"),
        "morph": str(d / f"morph_v{V}.bin"),
        "meta": meta,
    }


def run_v10(V: int, arm: str, extra_args: list[str], pin_cores: str | None = None) -> dict:
    vp = vocab_paths(V)
    meta = vp["meta"]
    cmd = [
        str(BIN),
        "--arm", arm,
        "--train", vp["train"],
        "--val", vp["val"],
        "--tree", vp["tree"],
        "--rank", vp["rank"],
        "--morph", vp["morph"],
        "--val-bytes", str(meta["val_bytes"]),
    ] + extra_args
    if pin_cores is not None:
        cmd = ["taskset", "-c", pin_cores] + cmd
    t0 = time.monotonic()
    proc = subprocess.run(cmd, cwd=str(HD_DIR), capture_output=True, text=True, check=True)
    wall_ms = int((time.monotonic() - t0) * 1000.0)

    raw = {}
    for line in proc.stdout.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            raw[k.strip()] = v.strip()

    val_bytes = int(raw["VAL_BYTES"])
    val_pred = int(raw["VAL_PRED_TOKENS"])
    scale = float(1 << 32) * float(val_bytes)

    loss_q32 = int(raw["LOSS_Q32"])
    top_q32 = int(raw["TOP_LOSS_Q32"])
    mid_q32 = int(raw["MID_LOSS_Q32"])
    fine_q32 = int(raw["FINE_LOSS_Q32"])
    leaf_q32 = int(raw["LEAF_LOSS_Q32"])

    train_toks = int(raw["TRAIN_TOKENS"])
    epochs = int(raw["EPOCHS"])
    train_ms = int(raw["TRAIN_PURE_MS"])
    tot_train_toks = train_toks * epochs
    train_toks_per_s = (1000.0 * float(tot_train_toks) / float(train_ms)) if train_ms > 0 else 0.0
    us_per_tok = float(int(raw["DECODE_NS"])) / (1000.0 * float(max(1, val_pred)))
    model_bytes = int(raw["MODEL_BYTES"])

    fire_l1_pct = 100.0 * float(int(raw["FIRE_L1_SUM"])) / float(max(1, int(raw["FIRE_L1_DEN"])))
    fire_leaf_pct = 100.0 * float(int(raw["FIRE_LEAF_SUM"])) / float(max(1, int(raw["FIRE_LEAF_DEN"]))) if int(raw["NUM_LEAF_NODES"]) > 0 else 0.0
    l1_polar = float(int(raw["L1_POLAR_SUM"])) / float(max(1, int(raw["L1_POLAR_DEN"])))
    leaf_polar = float(int(raw["LEAF_POLAR_SUM"])) / float(max(1, int(raw["LEAF_POLAR_DEN"]))) if int(raw["NUM_LEAF_NODES"]) > 0 else 0.0

    rec = {
        "arm": arm,
        "vocab_size": int(raw["VOCAB_SIZE"]),
        "tree_depth": int(raw["TREE_DEPTH"]),
        "num_leaf_nodes": int(raw["NUM_LEAF_NODES"]),
        "buckets": int(raw["BUCKETS"]),
        "leaf_buckets": int(raw["LEAF_BUCKETS"]),
        "leaf_clauses": int(raw["LEAF_CLAUSES"]),
        "threads": int(raw["THREADS"]),
        "shards": int(raw["SHARDS"]),
        "batch_toks": int(raw["BATCH_TOKS"]),
        "bb_native": int(raw["BB_NATIVE"]),
        "induct": int(raw["INDUCT"]),
        "train_tokens": train_toks,
        "epochs": epochs,
        "l1_bytes": int(raw["L1_BYTES"]),
        "leaf_bytes": int(raw["LEAF_BYTES"]),
        "ind_bytes": int(raw["IND_BYTES"]),
        "bb_bytes": int(raw["BB_BYTES"]),
        "model_bytes": model_bytes,
        "mib": round(model_bytes / (1024.0 * 1024.0), 4),
        "loss_q32": loss_q32,
        "val_bpb": round(float(loss_q32) / scale, 6),
        "d06_bpb": round(float(top_q32 + mid_q32) / scale, 6),
        "d78_bpb": round(float(fine_q32) / scale, 6),
        "d9_leaf_bpb": round(float(leaf_q32) / scale, 6),
        "val_pred_tokens": val_pred,
        "val_bytes": val_bytes,
        "avg_bytes_per_tok": round(float(val_bytes) / float(val_pred + 1), 3),
        "unigram_bpb": round(float(meta["baselines"]["unigram_bpb"]), 4),
        "bigram_bpb": round(float(meta["baselines"]["bigram_dirichlet_bpb"]), 4),
        "fire_l1_pct": round(fire_l1_pct, 3),
        "fire_leaf_pct": round(fire_leaf_pct, 3),
        "l1_polar": round(l1_polar, 2),
        "leaf_polar": round(leaf_polar, 2),
        "us_per_tok": round(us_per_tok, 3),
        "train_pure_ms": train_ms,
        "wall_ms": wall_ms,
        "train_toks_per_s": round(train_toks_per_s, 1),
        "train_bytes_per_s": round(train_toks_per_s * (float(meta["train_bytes"]) / float(meta["train_tokens"])), 1),
        "weight_hash": raw["WEIGHT_HASH"],
        "stderr": proc.stderr.strip(),
    }
    return rec


def compile_and_audit() -> dict:
    subprocess.run(
        ["gcc", "-std=c99", "-O3", "-march=native", "-pthread", "-Wall", "-Wextra", "-Werror",
         "-o", str(BIN), "hd_tm_v10_scale.c"],
        cwd=str(HD_DIR), check=True,
    )
    src_hits = {}
    for fn in ["hd_tm_v10_scale.c", "stream_bb_dyn.h", "hd_luts.h"]:
        p = HD_DIR / fn
        hits = [f"L{i}: {l.strip()}" for i, l in enumerate(p.read_text(encoding="utf-8").splitlines(), 1) if FP_SRC_RE.search(l)]
        src_hits[fn] = len(hits)
        assert len(hits) == 0, f"FP violation in {fn}: {hits[:5]}"

    asm = subprocess.check_output(["objdump", "-d", str(BIN)], text=True)
    fp_insns = []
    for line in asm.splitlines():
        parts = line.split("\t")
        if len(parts) >= 3:
            mnem = parts[2].strip().split()[0]
            if FP_ASM_RE.match(mnem):
                fp_insns.append(line.strip())
    assert len(fp_insns) == 0, f"FP CPU insns found: {fp_insns[:10]}"
    return {"src_hits": src_hits, "asm_fp_insns": len(fp_insns), "passed": True}


def run_gate0() -> None:
    print("[Gate 0] Compiling hd_tm_v10_scale.c and auditing FP=0...")
    fp_info = compile_and_audit()
    print("  FP=0 PASS:", fp_info)

    untrained = {}
    for V in (512, 4096, 8192):
        r = run_v10(V, f"v10_g0_unt_V{V}", ["--eval-untrained", "--buckets", "16", "--leaf-clauses", "512"], pin_cores="3")
        uni = r["unigram_bpb"]
        assert uni <= r["val_bpb"] <= 3.60, f"V={V} untrained BPB out of bounds: {r['val_bpb']} vs uni {uni}"
        untrained[f"V{V}"] = {
            "val_bpb": r["val_bpb"],
            "unigram_bpb": uni,
            "model_bytes": r["model_bytes"],
            "mib": r["mib"],
            "l1_bytes": r["l1_bytes"],
            "leaf_bytes": r["leaf_bytes"],
            "bb_bytes": r["bb_bytes"],
            "ind_bytes": r["ind_bytes"],
        }
        print(f"  Untrained V={V:4d}: Val BPB={r['val_bpb']:.4f} (>= Uni {uni:.4f}), MiB={r['mib']:.4f} (L1={r['l1_bytes']:,}B Leaf={r['leaf_bytes']:,}B)")

    # Bit-exact determinism at T=1 AND T=4 on V=8192!
    det = {}
    for T in (1, 4):
        args = ["--buckets", "16", "--leaf-clauses", "512", "--threads", str(T), "--train-tokens", "100000", "--epochs", "2", "--seed", "42"]
        r1 = run_v10(8192, f"v10_g0_det_T{T}_a", args, pin_cores="3" if T == 1 else None)
        r2 = run_v10(8192, f"v10_g0_det_T{T}_b", args, pin_cores="3" if T == 1 else None)
        assert r1["loss_q32"] == r2["loss_q32"] and r1["weight_hash"] == r2["weight_hash"], f"Determinism FAILED at T={T}!"
        det[f"T{T}"] = {
            "exact": True,
            "val_bpb": r1["val_bpb"],
            "loss_q32": r1["loss_q32"],
            "weight_hash": r1["weight_hash"],
        }
        print(f"  Determinism V=8192 T={T}: PASS (BPB={r1['val_bpb']:.4f}, hash={r1['weight_hash']})")

    out = {"gate0": "PASS", "fp_audit": fp_info, "untrained": untrained, "determinism": det}
    out_path = HD_DIR / "results_v10_gate0.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Saved -> {out_path}")


MC_CONFIGS = [
    ("v10_mc_V8192_B16_T1",      8192, 16, 1, 1,  256, "0",   ["--train-tokens", "600000", "--epochs", "2"]),
    ("v10_mc_V8192_B16_T2",      8192, 16, 2, 2,  128, "0,1", ["--train-tokens", "600000", "--epochs", "2"]),
    ("v10_mc_V8192_B16_T4",      8192, 16, 4, 4,  128, "0-3", ["--train-tokens", "600000", "--epochs", "2"]),
    ("v10_mc_V8192_B16_T4_bt64", 8192, 16, 4, 4,   64, "0-3", ["--train-tokens", "600000", "--epochs", "2"]),
    ("v10_mc_V8192_B16_T4_S16",  8192, 16, 4, 16, 128, "0-3", ["--train-tokens", "600000", "--epochs", "2"]),
    ("v10_mc_V8192_B64_T1",      8192, 64, 1, 1,  256, "0",   ["--train-tokens", "600000", "--epochs", "2"]),
    ("v10_mc_V8192_B64_T4",      8192, 64, 4, 4,  128, "0-3", ["--train-tokens", "600000", "--epochs", "2"]),
]

VOCAB_CONFIGS = [
    ("v10_full_V512_B16_BB1",         512,  16, 1, 512, 1, []),
    ("v10_full_V4096_B16_Lf512",     4096,  16, 1, 512, 1, []),
    ("v10_full_V8192_B16_Lf512_noBB",8192,  16, 1, 512, 0, []),
    ("v10_full_V8192_B16_Lf512",     8192,  16, 1, 512, 1, []),
    ("v10_full_V8192_B64_Lf512",     8192,  64, 1, 512, 1, []),
]


def run_mc() -> None:
    compile_and_audit()
    print("\n=== MULTI-CORE DETERMINISTIC BUCKET-SHARDED SCALING (V=8192, 600K toks x 2ep, IDLE SYSTEM) ===", flush=True)
    t1_ref = {}
    for arm, V, B, T, S, bt, pins, extra in MC_CONFIGS:
        args = [
            "--buckets", str(B), "--leaf-clauses", "512",
            "--threads", str(T), "--shards", str(S), "--batch-toks", str(bt), "--seed", "42",
        ] + extra
        r = run_v10(V, arm, args, pin_cores=pins)
        if T == 1:
            t1_ref[B] = r["train_toks_per_s"]
        r["speedup_vs_T1"] = round(r["train_toks_per_s"] / max(1.0, t1_ref.get(B, r["train_toks_per_s"])), 2)
        (HD_DIR / f"results_{arm}.json").write_text(json.dumps(r, indent=2) + "\n", encoding="utf-8")
        print(
            f"  [{arm:26s}] B={B:2d} T={T} S={S:2d} bt={bt:3d} | {r['train_toks_per_s']:8.0f} tok/s "
            f"({r['speedup_vs_T1']:.2f}x) | BPB={r['val_bpb']:.4f} | 1c_dec={r['us_per_tok']:.2f} us/tok | {r['train_pure_ms']/1000.0:.1f}s",
            flush=True,
        )


def run_vocab_subset(indices: list[int]) -> None:
    for idx in indices:
        arm, V, B, lb, lc, bb, extra = VOCAB_CONFIGS[idx]
        args = [
            "--buckets", str(B), "--leaf-buckets", str(lb), "--leaf-clauses", str(lc),
            "--bb-native", str(bb), "--threads", "4", "--shards", "4", "--batch-toks", "128",
            "--epochs", "4", "--seed", "42",
        ] + extra
        r = run_v10(V, arm, args, pin_cores="0-3")
        (HD_DIR / f"results_{arm}.json").write_text(json.dumps(r, indent=2) + "\n", encoding="utf-8")
        print(
            f"  [{arm:29s}] V={V:4d} BB={bb} MiB={r['mib']:6.3f} | Val BPB={r['val_bpb']:.4f} "
            f"(d0..6={r['d06_bpb']:.4f} d7..8={r['d78_bpb']:.4f} d9+={r['d9_leaf_bpb']:.4f} | "
            f"Bi={r['bigram_bpb']:.4f} Δ={r['val_bpb']-r['bigram_bpb']:+.4f}) | "
            f"1c_dec={r['us_per_tok']:.2f} us/tok | 4c_train={r['train_toks_per_s']:7.0f} tok/s ({r['train_pure_ms']/1000.0:.1f}s)",
            flush=True,
        )


def merge_summary() -> None:
    fp_info = compile_and_audit()
    mc_list = [json.loads((HD_DIR / f"results_{c[0]}.json").read_text()) for c in MC_CONFIGS if (HD_DIR / f"results_{c[0]}.json").exists()]
    vb_list = [json.loads((HD_DIR / f"results_{c[0]}.json").read_text()) for c in VOCAB_CONFIGS if (HD_DIR / f"results_{c[0]}.json").exists()]

    proj = {}
    by_arm = {x["arm"]: x for x in mc_list}
    if all(k in by_arm for k in ("v10_mc_V8192_B16_T4", "v10_mc_V8192_B16_T4_S16", "v10_mc_V8192_B64_T4")):
        b16_t4 = by_arm["v10_mc_V8192_B16_T4"]
        b16_s16 = by_arm["v10_mc_V8192_B16_T4_S16"]
        b64_t4 = by_arm["v10_mc_V8192_B64_T4"]
        s16_eff = b16_s16["train_toks_per_s"] / max(1.0, b16_t4["train_toks_per_s"])
        proj_16c_b16_tps = b16_t4["train_toks_per_s"] * 4.0 * min(1.0, s16_eff) * 0.85
        proj_16c_b64_tps = b64_t4["train_toks_per_s"] * 4.0 * min(1.0, s16_eff) * 0.85
        proj = {
            "measured_4c_B16_tps": b16_t4["train_toks_per_s"],
            "measured_4c_B16_16shard_tps": b16_s16["train_toks_per_s"],
            "measured_16shard_efficiency": round(s16_eff, 3),
            "measured_4c_B64_tps": b64_t4["train_toks_per_s"],
            "conservative_16c_B16_tps": round(proj_16c_b16_tps, 0),
            "conservative_16c_B64_tps": round(proj_16c_b64_tps, 0),
            "hours_per_epoch_200M_B16": round(200_000_000.0 / max(1.0, proj_16c_b16_tps) / 3600.0, 2),
            "hours_per_epoch_200M_B64": round(200_000_000.0 / max(1.0, proj_16c_b64_tps) / 3600.0, 2),
            "hours_4ep_200M_B64": round(4.0 * 200_000_000.0 / max(1.0, proj_16c_b64_tps) / 3600.0, 2),
        }

    out = {"fp_audit": fp_info, "multicore_bench": mc_list, "vocab_showdown": vb_list, "projection_16core_200M_toks": proj}
    out_path = HD_DIR / "results_v10_scale.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(proj, indent=2))
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) >= 2 else ""
    if mode == "--gate0":
        run_gate0()
    elif mode == "--mc":
        run_mc()
    elif mode == "--vocab":
        idxs = [int(x) for x in sys.argv[2:]]
        run_vocab_subset(idxs)
    elif mode == "--merge":
        merge_summary()
    else:
        print("Usage: run_v10_scale.py [--gate0 | --mc | --vocab <idx...> | --merge]")
        sys.exit(1)
