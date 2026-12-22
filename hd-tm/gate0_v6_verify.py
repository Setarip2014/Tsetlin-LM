#!/usr/bin/env python3
"""Gate 0 mandatory verification suite for HD-TM v6 (`hd_tm_v6.c`)."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

from run_v6 import run_hd_tm_v6

HD_DIR = Path(__file__).resolve().parent
SRC_V6 = HD_DIR / "hd_tm_v6.c"
LUTS_H = HD_DIR / "hd_luts.h"
BIN_V6 = HD_DIR / "hd_tm_v6"
META_JSON = HD_DIR / "data" / "data_meta.json"

FP_PATTERN = re.compile(r"\b(float|double|exp|log|tanh|sqrt)\b", re.IGNORECASE)
FP_ASM_PATTERN = re.compile(
    r"\b(addss|addsd|subss|subsd|mulss|mulsd|divss|divsd|sqrtss|sqrtsd|"
    r"cvtsi2ss|cvtsi2sd|cvtss2sd|cvtsd2ss|cvtss2si|cvtsd2si|cvttss2si|cvttsd2si|"
    r"ucomiss|ucomisd|comiss|comisd|fmadd|fmsub|fnmadd|fnmsub|"
    r"vaddss|vaddsd|vsubss|vsubsd|vmulss|vmulsd|vdivss|vdivsd|"
    r"vaddps|vaddpd|vsubps|vsubpd|vmulps|vmulpd|vdivps|vdivpd|fld|fstp|fadd|fmul)\b"
)


def check_fp0() -> dict:
    for p in (SRC_V6, LUTS_H):
        hits = []
        for idx, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if FP_PATTERN.search(line):
                hits.append(f"{p.name}:{idx}: {line.strip()}")
        assert not hits, f"FP=0 grep violation in {p.name}: {hits[:5]}"

    asm = subprocess.run(
        ["objdump", "-d", str(BIN_V6)],
        cwd=str(HD_DIR),
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    asm_hits = []
    for ln in asm.splitlines():
        parts = ln.split("\t")
        if len(parts) >= 3:
            mnem = parts[2].strip().split()[0] if parts[2].strip() else ""
            if FP_ASM_PATTERN.fullmatch(mnem):
                asm_hits.append(ln.strip())
    assert not asm_hits, f"FP CPU instructions in {BIN_V6.name}: {asm_hits[:5]}"
    print("[v6 Gate 0.1 PASS] FP=0 strict grep (0 matches) + objdump (0 FP instructions)")
    return {"grep_matches": 0, "fp_asm_instructions": 0}


def main() -> None:
    meta = json.loads(META_JSON.read_text(encoding="utf-8"))
    val_bytes = str(meta["val_bytes"])
    res = {"fp0": check_fp0(), "untrained_ce": {}, "decode_1c": {}}

    # Gate 0.2: Exact size-matched footprints & untrained CE sanity
    # Half-bucket (C=1024, top_i8=1) = 162,816 B. Induction = 36 B.
    combos = [
        ("1L_B16_dual",   16, 0,  0, 1024, 32 * 162816 + 36),
        ("2L_B8_L2B16",    8, 0, 16, 1024, 32 * 162816 + 36),  # EXACT byte match to 1L_B16_dual!
        ("1L_B16_trunk",  16, 1,  0, 1024, 33 * 162816 + 36),
        ("2L_B16_L2B1",   16, 0,  1, 1024, 33 * 162816 + 36),  # EXACT byte match to 1L_B16_trunk!
        ("2L_B64_L2B1",   64, 0,  1, 1024, 129 * 162816 + 36), # EXACT byte match to v5_B64_all!
    ]
    for name, b1, tr, b2, c2, exp_b in combos:
        rec, _ = run_hd_tm_v6(
            ["--arm", f"v6_g0_untr_{name}", "--buckets", str(b1), "--shared-trunk", str(tr),
             "--dual-key", "1", "--top-i8", "1", "--l2-buckets", str(b2), "--l2-clauses", str(c2),
             "--eval-untrained", "--val-bytes", val_bytes],
            pin_core=0,
        )
        assert rec["model_bytes"] == exp_b, f"{name}: bytes={rec['model_bytes']} != {exp_b}"
        assert 2.879 <= rec["val_bpb"] <= 3.50, f"{name}: untrained BPB {rec['val_bpb']} out of [2.879, 3.50]"
        assert rec["loss_q32"] == rec["l1_only_loss_q32"], f"{name}: untrained L2 must be zero-harm!"
        res["untrained_ce"][name] = {
            "model_bytes": rec["model_bytes"],
            "mib": rec["mib"],
            "val_bpb": rec["val_bpb"],
        }
        print(f"  [CE/Size OK] {name:14s}: {rec['model_bytes']:,} B ({rec['mib']:.2f} MiB), untrained BPB={rec['val_bpb']:.4f}")

    # Gate 0.3: Bit-exact determinism + 1+1 checkpoint resume on 2-Layer v6 (B1=16, B2=16, D2=1024)
    det_args = [
        "--arm", "v6_g0_det", "--buckets", "8", "--dual-key", "1", "--top-i8", "1",
        "--l2-buckets", "16", "--l2-clauses", "1024", "--l2-dim", "1024",
        "--train-tokens", "50000", "--epochs", "2", "--seed", "42", "--val-bytes", val_bytes,
    ]
    r1, _ = run_hd_tm_v6(det_args, pin_core=0)
    r2, _ = run_hd_tm_v6(det_args, pin_core=0)
    assert r1["loss_q32"] == r2["loss_q32"]
    assert r1["l1_only_loss_q32"] == r2["l1_only_loss_q32"]
    assert r1["weight_hash"] == r2["weight_hash"]

    ckpt_p = HD_DIR / "tmp_v6_g0_ckpt.bin"
    run_hd_tm_v6(
        ["--arm", "v6_g0_ckpt1", "--buckets", "8", "--dual-key", "1", "--top-i8", "1",
         "--l2-buckets", "16", "--l2-clauses", "1024", "--l2-dim", "1024",
         "--train-tokens", "50000", "--epochs", "1", "--seed", "42",
         "--save-ckpt", str(ckpt_p), "--val-bytes", val_bytes],
        pin_core=0,
    )
    rc2, _ = run_hd_tm_v6(
        ["--arm", "v6_g0_ckpt2", "--buckets", "8", "--dual-key", "1", "--top-i8", "1",
         "--l2-buckets", "16", "--l2-clauses", "1024", "--l2-dim", "1024",
         "--train-tokens", "50000", "--epochs", "2", "--seed", "42",
         "--load-ckpt", str(ckpt_p), "--val-bytes", val_bytes],
        pin_core=0,
    )
    ckpt_p.unlink(missing_ok=True)
    assert rc2["loss_q32"] == r1["loss_q32"], f"Ckpt resume LOSS_Q32 mismatch"
    assert rc2["weight_hash"] == r1["weight_hash"], f"Ckpt resume HASH mismatch"
    res["determinism"] = {
        "loss_q32": r1["loss_q32"],
        "l1_only_loss_q32": r1["l1_only_loss_q32"],
        "val_bpb": r1["val_bpb"],
        "l1_only_bpb": r1["l1_only_bpb"],
        "l2_delta_bpb": r1["l2_delta_bpb"],
        "weight_hash": r1["weight_hash"],
        "train_ms": r1["train_ms"],
        "ckpt_resume_bit_exact": True,
    }
    print(
        f"[v6 Gate 0.3 PASS] Determinism + 1+1 Ckpt-Resume (2L B1=8 B2=16, 50K x 2ep): "
        f"LOSS_Q32={r1['loss_q32']} (BPB={r1['val_bpb']:.4f}, L1={r1['l1_only_bpb']:.4f}, L2_d={r1['l2_delta_bpb']:+.4f}), "
        f"HASH={r1['weight_hash']}"
    )

    # Gate 0.4: Idle 1-core decode speed (1L vs 2L at ~5 MiB)
    for name, b1, tr, b2 in [
        ("1L_B16_dual",  16, 0,  0),
        ("1L_B16_trunk", 16, 1,  0),
        ("2L_B16_L2B1",  16, 0,  1),
        ("2L_B8_L2B16",   8, 0, 16),
    ]:
        rec, _ = run_hd_tm_v6(
            ["--arm", f"v6_g0_dec_{name}", "--buckets", str(b1), "--shared-trunk", str(tr),
             "--dual-key", "1", "--top-i8", "1", "--l2-buckets", str(b2), "--l2-clauses", "1024",
             "--eval-untrained", "--bench-decode-k", "10", "--val-bytes", val_bytes],
            pin_core=0,
        )
        res["decode_1c"][name] = {
            "us_per_tok": rec["us_per_tok"],
            "fire_l1_pct": rec["fire_l1_pct"],
            "fire_l2_pct": rec["fire_l2_pct"],
            "mib": rec["mib"],
        }
        print(
            f"[v6 Gate 0.4] 1c idle decode {name:14s} ({rec['mib']:.2f} MiB, F1={rec['fire_l1_pct']:.2f}% F2={rec['fire_l2_pct']:.2f}%): "
            f"{rec['us_per_tok']:.2f} us/tok"
        )

    out_p = HD_DIR / "results_v6_gate0.json"
    out_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"[v6 Gate 0 PASS] Saved -> {out_p}")


if __name__ == "__main__":
    main()
