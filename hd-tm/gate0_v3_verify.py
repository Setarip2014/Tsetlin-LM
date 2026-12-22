#!/usr/bin/env python3
"""Gate 0 mandatory verification suite for HD-TM v3 (`hd_tm_v3.c`)."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

from run_v3 import run_hd_tm_v3

HD_DIR = Path(__file__).resolve().parent
SRC_V3 = HD_DIR / "hd_tm_v3.c"
LUTS_H = HD_DIR / "hd_luts.h"
BIN_V3 = HD_DIR / "hd_tm_v3"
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
    for p in (SRC_V3, LUTS_H):
        hits = []
        for idx, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if FP_PATTERN.search(line):
                hits.append(f"{p.name}:{idx}: {line.strip()}")
        assert not hits, f"FP=0 grep violation in {p.name}: {hits[:5]}"

    asm = subprocess.run(
        ["objdump", "-d", str(BIN_V3)],
        cwd=str(HD_DIR),
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    asm_hits = [ln.strip() for ln in asm.splitlines() if FP_ASM_PATTERN.search(ln)]
    assert not asm_hits, f"FP CPU instructions in {BIN_V3.name}: {asm_hits[:5]}"
    print("[v3 Gate 0.1 PASS] FP=0 strict grep (0 matches) + objdump (0 FP instructions)")
    return {"grep_matches": 0, "fp_asm_instructions": 0}


def main() -> None:
    meta = json.loads(META_JSON.read_text(encoding="utf-8"))
    val_bytes = str(meta["val_bytes"])

    res = {"fp0": check_fp0(), "untrained_ce": {}, "scaling_sizes": {}, "decode_1c": {}}

    # Gate 0.2: Untrained CE sanity + exact footprint parity for C=2048 (--induct 1 -> 293,915 B <= 298 KiB)
    for mode in ("lag0", "2lag", "2lag_slow", "3lag"):
        rec, _ = run_hd_tm_v3(
            ["--arm", f"v3_g0_untr_{mode}", "--ctx-mode", mode, "--pool", "2048",
             "--dim", "4096", "--induct", "1", "--eval-untrained", "--val-bytes", val_bytes],
            pin_core=0,
        )
        assert rec["model_bytes"] == 293915, f"{mode}: bytes={rec['model_bytes']} != 293915"
        assert rec["model_bytes"] <= 298 * 1024, f"{mode}: exceeded 298 KiB"
        assert 2.879 <= rec["val_bpb"] <= 3.50, f"{mode}: untrained BPB {rec['val_bpb']} out of [2.879, 3.50]"
        res["untrained_ce"][mode] = {
            "model_bytes": rec["model_bytes"],
            "kib": rec["kib"],
            "val_bpb": rec["val_bpb"],
        }
        print(f"  [CE/Size OK] {mode:9s} C=2048+induct: {rec['model_bytes']} B ({rec['kib']:.2f} KiB), untrained BPB={rec['val_bpb']:.4f}")

    # Verify scaling sizes (C=4096 and C=8192)
    for pool_c, exp_b in ((4096, 587803), (8192, 1175579)):
        rec, _ = run_hd_tm_v3(
            ["--arm", f"v3_g0_sz_{pool_c}", "--ctx-mode", "2lag", "--pool", str(pool_c),
             "--dim", "4096", "--induct", "1", "--allow-over-budget", "--eval-untrained", "--val-bytes", val_bytes],
            pin_core=0,
        )
        assert rec["model_bytes"] == exp_b, f"C={pool_c}: bytes={rec['model_bytes']} != {exp_b}"
        assert 2.879 <= rec["val_bpb"] <= 3.50
        res["scaling_sizes"][str(pool_c)] = {"model_bytes": rec["model_bytes"], "kib": rec["kib"], "val_bpb": rec["val_bpb"]}
        print(f"  [Scale Size OK] C={pool_c}+induct: {rec['model_bytes']} B ({rec['kib']:.2f} KiB), untrained BPB={rec['val_bpb']:.4f}")

    # Gate 0.3: Bit-exact determinism with --induct 1 (50K x 2ep) + checkpoint 1+1 bit-exact verification
    det_args = [
        "--arm", "v3_g0_det", "--ctx-mode", "2lag", "--pool", "2048", "--dim", "4096",
        "--induct", "1", "--train-tokens", "50000", "--epochs", "2", "--seed", "42",
        "--val-bytes", val_bytes,
    ]
    r1, _ = run_hd_tm_v3(det_args, pin_core=0)
    r2, _ = run_hd_tm_v3(det_args, pin_core=0)
    assert r1["loss_q32"] == r2["loss_q32"], f"Determinism LOSS_Q32 mismatch: {r1['loss_q32']} != {r2['loss_q32']}"
    assert r1["weight_hash"] == r2["weight_hash"], f"Determinism HASH mismatch: {r1['weight_hash']} != {r2['weight_hash']}"

    ckpt_p = HD_DIR / "tmp_g0_ckpt.bin"
    rc1, _ = run_hd_tm_v3(
        ["--arm", "v3_g0_ckpt1", "--ctx-mode", "2lag", "--pool", "2048", "--dim", "4096",
         "--induct", "1", "--train-tokens", "50000", "--epochs", "1", "--seed", "42",
         "--save-ckpt", str(ckpt_p), "--val-bytes", val_bytes],
        pin_core=0,
    )
    rc2, _ = run_hd_tm_v3(
        ["--arm", "v3_g0_ckpt2", "--ctx-mode", "2lag", "--pool", "2048", "--dim", "4096",
         "--induct", "1", "--train-tokens", "50000", "--epochs", "2", "--seed", "42",
         "--load-ckpt", str(ckpt_p), "--val-bytes", val_bytes],
        pin_core=0,
    )
    ckpt_p.unlink(missing_ok=True)
    assert rc2["loss_q32"] == r1["loss_q32"], f"Ckpt resume LOSS_Q32 mismatch: {rc2['loss_q32']} != {r1['loss_q32']}"
    assert rc2["weight_hash"] == r1["weight_hash"], f"Ckpt resume HASH mismatch: {rc2['weight_hash']} != {r1['weight_hash']}"
    res["determinism"] = {
        "loss_q32": r1["loss_q32"],
        "val_bpb": r1["val_bpb"],
        "weight_hash": r1["weight_hash"],
        "train_ms": r1["train_ms"],
        "ckpt_resume_bit_exact": True,
        "wh": r1["wh"],
    }
    print(f"[v3 Gate 0.3 PASS] Determinism + Ckpt-Resume (2lag+induct 50K x 2ep): LOSS_Q32={r1['loss_q32']} (BPB={r1['val_bpb']:.4f}), HASH={r1['weight_hash']} (train={r1['train_ms']}ms)")

    # Gate 0.4: 1-core decode speed <= 15.0 us/tok at C=2048, D=4096 with --induct 1
    for mode in ("lag0", "2lag", "2lag_slow", "3lag"):
        rec, _ = run_hd_tm_v3(
            ["--arm", f"v3_g0_dec_{mode}", "--ctx-mode", mode, "--pool", "2048", "--dim", "4096",
             "--induct", "1", "--eval-untrained", "--bench-decode-k", "10", "--val-bytes", val_bytes],
            pin_core=0,
        )
        print(f"[v3 Gate 0.4] 1c decode {mode:9s} C=2048+induct (k=10, Fire={rec['fire_pct']:.2f}%): {rec['us_per_tok']:.2f} us/tok (target <= 15.0)")
        assert rec["us_per_tok"] <= 15.0, f"Decode exceeded 15 us/tok on {mode}: {rec['us_per_tok']}"
        res["decode_1c"][mode] = {"us_per_tok": rec["us_per_tok"], "fire_pct": rec["fire_pct"]}

    out_p = HD_DIR / "results_v3_gate0.json"
    out_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"[v3 Gate 0 PASS] Saved -> {out_p}")


if __name__ == "__main__":
    main()
