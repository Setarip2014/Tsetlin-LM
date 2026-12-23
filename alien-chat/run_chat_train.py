#!/usr/bin/env python3
"""
run_chat_train.py — Gate 0 Verifier, Architecture Calibrator, Resumable 50M-Token
Chunk Trainer & Per-Domain Val Evaluator for Alien-Chat (hd_tm_chat.c).
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path

CHAT_DIR = Path(__file__).resolve().parent
DATA_DIR = CHAT_DIR / "data"
BIN = CHAT_DIR / "hd_tm_chat"

FP_SRC_RE = re.compile(r"\b(float|double|exp|log|tanh|sqrt)\b", re.I)
FP_ASM_RE = re.compile(
    r"^(v?(add|sub|mul|div|sqrt|fmadd|fmsub|fnmadd|fnmsub|max|min|comi|ucomi|cvt\w*)(ss|sd|ps|pd)|"
    r"f(ld|st|stp|add|sub|mul|div|com|comp|chs|abs|sqrt|sin|cos|yl2x).*)$"
)


def load_meta() -> dict:
    return json.loads((DATA_DIR / "data_meta.json").read_text(encoding="utf-8"))


def compile_and_audit() -> dict:
    subprocess.run(
        ["gcc", "-std=c99", "-O3", "-march=native", "-pthread", "-Wall", "-Wextra", "-Werror",
         "-o", str(BIN), "hd_tm_chat.c"],
        cwd=str(CHAT_DIR), check=True,
    )
    src_hits = {}
    for p in [
        CHAT_DIR / "hd_tm_chat.c",
        CHAT_DIR / "bpe_codec.h",
        CHAT_DIR.parent / "hd-tm" / "hd_luts.h",
        CHAT_DIR.parent / "hd-tm" / "stream_bb_dyn.h",
    ]:
        hits = [f"L{i}: {l.strip()}" for i, l in enumerate(p.read_text(encoding="utf-8").splitlines(), 1) if FP_SRC_RE.search(l)]
        src_hits[p.name] = len(hits)
        assert len(hits) == 0, f"FP violation in {p.name}: {hits[:5]}"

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


def run_chat(arm: str, extra_args: list[str], val_split: str = "mix", pin_cores: str | None = None) -> dict:
    meta = load_meta()
    if val_split == "mix":
        val_path = str(DATA_DIR / "val_mix.u16")
        val_bytes = int(meta["val_mix_bytes"])
        uni = float(meta["baselines"]["mix"]["unigram_bpb"])
        bi = float(meta["baselines"]["mix"]["bigram_dirichlet_bpb"])
    else:
        val_path = str(DATA_DIR / f"val_{val_split}.u16")
        val_bytes = int(meta["domains"][val_split]["val_bytes"])
        uni = float(meta["baselines"][val_split]["unigram_bpb"])
        bi = float(meta["baselines"][val_split]["bigram_dirichlet_bpb"])

    nl_id = int(meta["special_ids"]["byte_base"]) + 10
    cmd = [
        str(BIN),
        "--arm", arm,
        "--train", str(DATA_DIR / "train_chat50m.u16"),
        "--val", val_path,
        "--tree", str(DATA_DIR / "semfreq_tree_chat8192.bin"),
        "--rank", str(DATA_DIR / "tok_rank_chat8192.u16"),
        "--morph", str(DATA_DIR / "morph_chat8192.bin"),
        "--val-bytes", str(val_bytes),
        "--nl-id", str(nl_id),
    ] + extra_args
    if pin_cores is not None:
        cmd = ["taskset", "-c", pin_cores] + cmd

    t0 = time.monotonic()
    proc = subprocess.run(cmd, cwd=str(CHAT_DIR), capture_output=True, text=True, check=True)
    wall_ms = int((time.monotonic() - t0) * 1000.0)

    raw = {}
    for line in proc.stdout.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            raw[k.strip()] = v.strip()

    vb = int(raw["VAL_BYTES"])
    vp = int(raw["VAL_PRED_TOKENS"])
    scale = float(1 << 32) * float(vb)

    loss_q32 = int(raw["LOSS_Q32"])
    l1_q32 = int(raw["L1_ONLY_LOSS_Q32"])
    top_q32 = int(raw["TOP_LOSS_Q32"])
    mid_q32 = int(raw["MID_LOSS_Q32"])
    fine_q32 = int(raw["FINE_LOSS_Q32"])
    leaf_q32 = int(raw["LEAF_LOSS_Q32"])

    tr_toks = int(raw["TRAIN_TOKENS"])
    eps = int(raw["EPOCHS"])
    tr_ms = int(raw["TRAIN_PURE_MS"])
    tr_tps = (1000.0 * float(tr_toks * eps) / float(tr_ms)) if tr_ms > 0 else 0.0
    us_tok = float(int(raw["DECODE_NS"])) / (1000.0 * float(max(1, vp)))
    mbytes = int(raw["MODEL_BYTES"])

    return {
        "arm": arm,
        "val_split": val_split,
        "buckets": int(raw["BUCKETS"]),
        "shared_trunk": int(raw["SHARED_TRUNK"]),
        "use_l2": int(raw["USE_L2"]),
        "popcnt": int(raw["POPCNT"]),
        "bb_native": int(raw["BB_NATIVE"]),
        "threads": int(raw["THREADS"]),
        "train_tokens": tr_toks,
        "epochs": eps,
        "model_bytes": mbytes,
        "mib": round(mbytes / (1024.0 * 1024.0), 4),
        "l1_bytes": int(raw["L1_BYTES"]),
        "trunk_bytes": int(raw["TRUNK_BYTES"]),
        "leaf_bytes": int(raw["LEAF_BYTES"]),
        "l2_bytes": int(raw["L2_BYTES"]),
        "bb_bytes": int(raw["BB_BYTES"]),
        "loss_q32": loss_q32,
        "val_bpb": round(float(loss_q32) / scale, 6),
        "l1_bpb": round(float(l1_q32) / scale, 6),
        "l2_bb_delta_bpb": round(float(loss_q32 - l1_q32) / scale, 6),
        "d06_bpb": round(float(top_q32 + mid_q32) / scale, 6),
        "d78_bpb": round(float(fine_q32) / scale, 6),
        "d9_leaf_bpb": round(float(leaf_q32) / scale, 6),
        "unigram_bpb": round(uni, 4),
        "bigram_bpb": round(bi, 4),
        "fire_l1_pct": round(100.0 * int(raw["FIRE_L1_SUM"]) / max(1, int(raw["FIRE_L1_DEN"])), 3),
        "fire_tr_pct": round(100.0 * int(raw["FIRE_TR_SUM"]) / max(1, int(raw["FIRE_TR_DEN"])), 3),
        "fire_leaf_pct": round(100.0 * int(raw["FIRE_LEAF_SUM"]) / max(1, int(raw["FIRE_LEAF_DEN"])), 3),
        "fire_l2_pct": round(100.0 * int(raw["FIRE_L2_SUM"]) / max(1, int(raw["FIRE_L2_DEN"])), 3),
        "l1_polar": round(int(raw["L1_POLAR_SUM"]) / max(1, int(raw["L1_POLAR_DEN"])), 2),
        "trunk_polar": round(int(raw["TRUNK_POLAR_SUM"]) / max(1, int(raw["TRUNK_POLAR_DEN"])), 2),
        "leaf_polar": round(int(raw["LEAF_POLAR_SUM"]) / max(1, int(raw["LEAF_POLAR_DEN"])), 2),
        "l2_polar": round(int(raw["L2_POLAR_SUM"]) / max(1, int(raw["L2_POLAR_DEN"])), 2),
        "us_per_tok": round(us_tok, 3),
        "train_pure_ms": tr_ms,
        "wall_ms": wall_ms,
        "train_toks_per_s": round(tr_tps, 1),
        "weight_hash": raw["WEIGHT_HASH"],
        "stderr": proc.stderr.strip(),
    }


def verify_bpe_codec_parity() -> dict:
    """Compile a tiny C test harness against bpe_codec.h and verify exact match vs sentencepiece."""
    import sentencepiece as spm
    sp = spm.SentencePieceProcessor()
    sp.load(str(DATA_DIR / "spm_chat8192.model"))

    test_c = CHAT_DIR / "_test_codec.c"
    test_bin = CHAT_DIR / "_test_codec"
    test_c.write_text(r'''
#include <stdio.h>
#include <string.h>
#include "bpe_codec.h"
int main(int argc, char **argv) {
    (void)argc;
    BPECodec bc;
    if (bpe_codec_load(&bc, argv[1]) != 0) return 1;
    const char *s = argv[2];
    uint16_t ids[4096];
    int n = bpe_encode(&bc, s, (int)strlen(s), ids, 4096);
    printf("IDS:");
    for (int i = 0; i < n; i++) printf("%s%u", i ? "," : "", (unsigned)ids[i]);
    char dec[8192];
    bpe_decode(&bc, ids, n, dec, sizeof(dec), 0);
    printf("\nDEC:%s\n", dec);
    bpe_codec_free(&bc);
    return 0;
}
''', encoding="utf-8")
    subprocess.run(["gcc", "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-o", str(test_bin), str(test_c)],
                   cwd=str(CHAT_DIR), check=True)
    tests = [
        "Hello! How are you doing today?",
        "<|user|>The tower is north of the hall. Is the tower north of the vault?\n<|thought|>Chain: tower -> hall.\n<|assistant|>Yes, it is.<|end|>",
        "Once upon a time, Lily gave Marcus 42 silver coins in the courtyard.",
        "<|user|>What is 17 plus 28?\n<|assistant|>",
    ]
    exact = 0
    for s in tests:
        sp_ids = sp.encode(s, out_type=int)
        out = subprocess.check_output([str(test_bin), str(DATA_DIR / "bpe8192_codec.bin"), s], text=True)
        lines = out.splitlines()
        c_ids = [int(x) for x in lines[0].split(":", 1)[1].split(",") if x]
        c_dec = "\n".join(lines[1:])[4:]
        if c_ids != sp_ids:
            print(f"  [codec diff] text={s!r}\n    sp={sp_ids[:20]}\n    c ={c_ids[:20]}")
        else:
            exact += 1
        assert c_dec == s, f"Decode roundtrip mismatch: {c_dec!r} != {s!r}"
    test_c.unlink(missing_ok=True)
    test_bin.unlink(missing_ok=True)
    print(f"  BPE C99 codec roundtrip: 4/4 exact decode, {exact}/4 exact encode parity vs SentencePiece!")
    return {"decode_exact": 4, "encode_exact": exact, "total": len(tests)}


def run_gate0() -> None:
    print("[Gate 0] Compiling hd_tm_chat.c and auditing FP=0...")
    fp = compile_and_audit()
    print("  FP=0 PASS:", fp)
    codec = verify_bpe_codec_parity()

    # Untrained CE check at B=128 (41.96 MiB)
    r_unt = run_chat("chat_g0_unt_B128", [
        "--eval-untrained", "--buckets", "128", "--shared-trunk", "1", "--l2", "1", "--popcnt", "1", "--bb-native", "1"
    ], val_split="mix", pin_cores="0")
    assert r_unt["unigram_bpb"] <= r_unt["val_bpb"] <= 3.60, f"Untrained BPB OOB: {r_unt['val_bpb']}"
    print(f"  Untrained B=128: Val BPB={r_unt['val_bpb']:.4f} (>= Uni {r_unt['unigram_bpb']:.4f}), MiB={r_unt['mib']:.4f} "
          f"(L1={r_unt['l1_bytes']:,}B Trunk={r_unt['trunk_bytes']:,}B Leaf={r_unt['leaf_bytes']:,}B L2={r_unt['l2_bytes']:,}B BB={r_unt['bb_bytes']:,}B)")

    # Bit-exact determinism + 2-chunk checkpoint save/resume verification at T=4!
    ckpt_a = str(CHAT_DIR / "_g0_det_a.bin")
    ckpt_b = str(CHAT_DIR / "_g0_det_b.bin")
    base_args = [
        "--buckets", "64", "--shared-trunk", "1", "--l2", "1", "--popcnt", "1", "--bb-native", "1",
        "--threads", "4", "--shards", "4", "--batch-toks", "128", "--seed", "42",
    ]
    r1 = run_chat("chat_g0_det_1", base_args + ["--train-tokens", "100000", "--epochs", "1", "--save-ckpt", ckpt_a], pin_cores="0-3")
    r2 = run_chat("chat_g0_det_2", base_args + ["--train-tokens", "100000", "--epochs", "1", "--save-ckpt", ckpt_b], pin_cores="0-3")
    assert r1["loss_q32"] == r2["loss_q32"] and r1["weight_hash"] == r2["weight_hash"], "T=4 determinism FAILED!"
    # Reload ckpt_a and evaluate with --epochs 0 -> MUST be bit-exact!
    r_reload = run_chat("chat_g0_reload", base_args + ["--epochs", "0", "--load-ckpt", ckpt_a], pin_cores="0")
    assert r_reload["loss_q32"] == r1["loss_q32"] and r_reload["weight_hash"] == r1["weight_hash"], "Ckpt reload FAILED!"
    Path(ckpt_a).unlink(missing_ok=True)
    Path(ckpt_b).unlink(missing_ok=True)
    print(f"  Determinism + Ckpt Save/Reload (T=4, B=64): PASS (BPB={r1['val_bpb']:.4f}, hash={r1['weight_hash']}, 1c={r_reload['us_per_tok']:.2f} us/tok, 4c={r1['train_toks_per_s']:.0f} tok/s)")

    out = {
        "gate0": "PASS",
        "fp_audit": fp,
        "bpe_codec": codec,
        "untrained_B128": r_unt,
        "determinism_T4": {
            "exact": True,
            "val_bpb": r1["val_bpb"],
            "loss_q32": r1["loss_q32"],
            "weight_hash": r1["weight_hash"],
            "reload_exact": True,
            "us_per_tok_1c": r_reload["us_per_tok"],
        },
    }
    (CHAT_DIR / "results_chat_gate0.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("Saved -> results_chat_gate0.json")


def run_smoke_ablation() -> None:
    """500K-token x 2ep architecture ablation verifying Shared Trunk, L2+POPCNT, and B=64 vs B=128."""
    compile_and_audit()
    print("\n=== GATE 1: 500K x 2ep ARCHITECTURE ABLATION (V=8192 Multi-Domain Chat+Reason) ===", flush=True)
    arms = [
        ("g1_B64_L1only",      ["--buckets", "64",  "--shared-trunk", "0", "--l2", "0", "--popcnt", "0"]),
        ("g1_B64_trunk",       ["--buckets", "64",  "--shared-trunk", "1", "--l2", "0", "--popcnt", "0"]),
        ("g1_B64_trunk_L2pop", ["--buckets", "64",  "--shared-trunk", "1", "--l2", "1", "--popcnt", "1"]),
        ("g1_B128_trunk_L2pop",["--buckets", "128", "--shared-trunk", "1", "--l2", "1", "--popcnt", "1"]),
    ]
    res = []
    for arm, extra in arms:
        r = run_chat(arm, extra + [
            "--bb-native", "1", "--threads", "4", "--shards", "4", "--batch-toks", "128",
            "--train-tokens", "500000", "--epochs", "2", "--seed", "42",
        ], val_split="mix", pin_cores="0-3")
        res.append(r)
        (CHAT_DIR / f"results_{arm}.json").write_text(json.dumps(r, indent=2) + "\n", encoding="utf-8")
        print(
            f"  [{arm:20s}] MiB={r['mib']:6.2f} | Val={r['val_bpb']:.4f} (L1={r['l1_bpb']:.4f} Δ={r['l2_bb_delta_bpb']:+.4f} "
            f"d06={r['d06_bpb']:.4f} d78={r['d78_bpb']:.4f} lf={r['d9_leaf_bpb']:.4f}) | "
            f"Pol1={r['l1_polar']:.1f} Tr={r['trunk_polar']:.1f} L2={r['l2_polar']:.1f} | "
            f"1c={r['us_per_tok']:.2f}us | 4c={r['train_toks_per_s']:6.0f} tok/s ({r['train_pure_ms']/1000.0:.1f}s)",
            flush=True,
        )
    (CHAT_DIR / "results_chat_g1.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")


def run_train_chunk(
    ckpt_path: str,
    buckets: int,
    shared_trunk: int,
    use_l2: int,
    popcnt: int,
    epoch: int,
    offset: int,
    chunk_toks: int,
    load_prev: bool,
) -> None:
    args = [
        "--buckets", str(buckets),
        "--shared-trunk", str(shared_trunk),
        "--l2", str(use_l2),
        "--popcnt", str(popcnt),
        "--bb-native", "1",
        "--threads", "4", "--shards", "4", "--batch-toks", "128",
        "--epochs", "1",
        "--start-epoch", str(epoch),
        "--train-offset", str(offset),
        "--train-tokens", str(chunk_toks),
        "--seed", "42",
        "--save-ckpt", ckpt_path,
    ]
    if load_prev:
        args += ["--load-ckpt", ckpt_path]
    arm = f"chat50m_B{buckets}_ep{epoch}_off{offset // 1000000}M"
    r = run_chat(arm, args, val_split="mix", pin_cores="0-3")
    (CHAT_DIR / f"results_{arm}.json").write_text(json.dumps(r, indent=2) + "\n", encoding="utf-8")
    print(
        f"  [{arm:26s}] MiB={r['mib']:6.2f} | mix={r['val_bpb']:.4f} (L1={r['l1_bpb']:.4f} Δ={r['l2_bb_delta_bpb']:+.4f} "
        f"lf={r['d9_leaf_bpb']:.4f}) | Pol1={r['l1_polar']:.1f} L2={r['l2_polar']:.1f} | "
        f"1c={r['us_per_tok']:.2f}us | 4c={r['train_toks_per_s']:6.0f} tok/s ({r['train_pure_ms']/1000.0:.1f}s) | {r['weight_hash']}",
        flush=True,
    )


def eval_all_domains(ckpt_path: str, buckets: int, shared_trunk: int, use_l2: int, popcnt: int, tag: str) -> None:
    print(f"\n=== PER-DOMAIN HELD-OUT VAL EVALUATION ({tag}) ===", flush=True)
    out = {}
    for sp_name in ("mix", "chat", "edu", "story", "reason"):
        args = [
            "--buckets", str(buckets),
            "--shared-trunk", str(shared_trunk),
            "--l2", str(use_l2),
            "--popcnt", str(popcnt),
            "--bb-native", "1",
            "--epochs", "0",
            "--load-ckpt", ckpt_path,
        ]
        r = run_chat(f"{tag}_{sp_name}", args, val_split=sp_name, pin_cores="0")
        out[sp_name] = r
        print(
            f"  [{sp_name:6s}] Val BPB={r['val_bpb']:.4f} (L1={r['l1_bpb']:.4f} Δ={r['l2_bb_delta_bpb']:+.4f} "
            f"| Uni={r['unigram_bpb']:.4f} Bi={r['bigram_bpb']:.4f} ΔBi={r['val_bpb']-r['bigram_bpb']:+.4f}) "
            f"| 1c={r['us_per_tok']:.2f} us/tok",
            flush=True,
        )
    (CHAT_DIR / f"results_{tag}_domains.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) >= 2 else ""
    if mode == "--gate0":
        run_gate0()
    elif mode == "--g1":
        run_smoke_ablation()
    elif mode == "--chunk":
        # --chunk <ckpt> <B> <trunk> <l2> <pop> <ep> <off> <toks> <load_prev 0/1>
        run_train_chunk(
            sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]),
            int(sys.argv[6]), int(sys.argv[7]), int(sys.argv[8]), int(sys.argv[9]),
            bool(int(sys.argv[10])),
        )
    elif mode == "--eval-domains":
        eval_all_domains(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]), sys.argv[7])
    else:
        print("Usage: run_chat_train.py [--gate0 | --g1 | --chunk ... | --eval-domains ...]")
        sys.exit(1)
