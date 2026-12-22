#!/usr/bin/env python3
"""Gate 0 mandatory verification suite for HD-TM v5 (`hd_tm_v5.c`)."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

from run_v5 import run_hd_tm_v5

HD_DIR = Path(__file__).resolve().parent
SRC_V5 = HD_DIR / "hd_tm_v5.c"
LUTS_H = HD_DIR / "hd_luts.h"
BIN_V5 = HD_DIR / "hd_tm_v5"
META_JSON = HD_DIR / "data" / "data_meta.json"

FP_PATTERN = re.compile(r"\b(float|double|exp|log|tanh|sqrt)\b", re.IGNORECASE)
FP_ASM_PATTERN = re.compile(
    r"\b(addss|addsd|subss|subsd|mulss|mulsd|divss|divsd|sqrtss|sqrtsd|"
    r"cvtsi2ss|cvtsi2sd|cvtss2sd|cvtsd2ss|cvtss2si|cvtsd2si|cvttss2si|cvttsd2si|"
    r"ucomiss|ucomisd|comiss|comisd|fmadd|fmsub|fnmadd|fnmsub|"
    r"vaddss|vaddsd|vsubss|vsubsd|vmulss|vmulsd|vdivss|vdivsd|"
    r"vaddps|vaddpd|vsubps|vsubpd|vmulps|vmulpd|vdivps|vdivpd|fld|fstp|fadd|fmul)\b"
)


def expected_bytes(B: int, shared_trunk: int, dual_key: int, top_i8: int, trunk_top_i8: int | None = None, induct: int = 1) -> int:
    # Base C=2048 bucket int4 = 293,888 B; +31,744 B if top_i8=1
    # Half C=1024 bucket int4 = 146,944 B; +15,872 B if top_i8=1
    routed = (B * 2 * (146944 + (15872 if top_i8 else 0))) if dual_key else (B * (293888 + (31744 if top_i8 else 0)))
    tti8 = top_i8 if trunk_top_i8 is None else trunk_top_i8
    trunk = (146944 + (15872 if tti8 else 0)) if shared_trunk else 0
    ind = 36 if induct else 0
    return routed + trunk + ind


def check_fp0() -> dict:
    for p in (SRC_V5, LUTS_H):
        hits = []
        for idx, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if FP_PATTERN.search(line):
                hits.append(f"{p.name}:{idx}: {line.strip()}")
        assert not hits, f"FP=0 grep violation in {p.name}: {hits[:5]}"

    asm = subprocess.run(
        ["objdump", "-d", str(BIN_V5)],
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
    assert not asm_hits, f"FP CPU instructions in {BIN_V5.name}: {asm_hits[:5]}"
    print("[v5 Gate 0.1 PASS] FP=0 strict grep (0 matches) + objdump (0 FP instructions)")
    return {"grep_matches": 0, "fp_asm_instructions": 0}


def main() -> None:
    meta = json.loads(META_JSON.read_text(encoding="utf-8"))
    val_bytes = str(meta["val_bytes"])

    res = {"fp0": check_fp0(), "untrained_ce": {}, "decode_1c": {}}

    # Gate 0.2: Untrained CE sanity + exact footprints across all v5 B=64 combinations
    combos = [
        ("base_B64",          0, 0, 0, -1),
        ("trunk_B64",         1, 0, 0, -1),
        ("dual_B64",          0, 1, 0, -1),
        ("topi8_B64",         0, 0, 1, -1),
        ("all_B64_tr_i4",     1, 1, 1,  0),
        ("all_B64_tr_i8",     1, 1, 1,  1),
    ]
    for name, tr, dk, ti8, tti8 in combos:
        exp_b = expected_bytes(64, tr, dk, ti8, None if tti8 < 0 else tti8, 1)
        args = [
            "--arm", f"v5_g0_untr_{name}", "--ctx-mode", "4gram_slow", "--buckets", "64",
            "--dim", "4096", "--induct", "1",
            "--shared-trunk", str(tr), "--dual-key", str(dk), "--top-i8", str(ti8),
            "--eval-untrained", "--val-bytes", val_bytes,
        ]
        if tti8 >= 0:
            args += ["--trunk-top-i8", str(tti8)]
        rec, _ = run_hd_tm_v5(args, pin_core=0)
        assert rec["model_bytes"] == exp_b, f"{name}: bytes={rec['model_bytes']} != {exp_b}"
        assert 2.879 <= rec["val_bpb"] <= 3.50, f"{name}: untrained BPB {rec['val_bpb']} out of [2.879, 3.50]"
        res["untrained_ce"][name] = {
            "C_total": rec["C_total"],
            "C_active": rec["C_active"],
            "model_bytes": rec["model_bytes"],
            "mib": rec["mib"],
            "val_bpb": rec["val_bpb"],
        }
        print(
            f"  [CE/Size OK] {name:14s}: {rec['model_bytes']:,} B ({rec['mib']:.2f} MiB), "
            f"C_act={rec['C_active']}, C_tot={rec['C_total']:,}, untrained BPB={rec['val_bpb']:.4f}"
        )

    # Gate 0.3: Bit-exact determinism + 1+1 checkpoint save/resume on --shared-trunk 1 --dual-key 1 --top-i8 1
    det_args = [
        "--arm", "v5_g0_det_all", "--ctx-mode", "4gram_slow", "--buckets", "64", "--dim", "4096",
        "--shared-trunk", "1", "--dual-key", "1", "--top-i8", "1", "--top-wmax", "31",
        "--induct", "1", "--train-tokens", "50000", "--epochs", "2", "--seed", "42",
        "--val-bytes", val_bytes,
    ]
    r1, _ = run_hd_tm_v5(det_args, pin_core=0)
    r2, _ = run_hd_tm_v5(det_args, pin_core=0)
    assert r1["loss_q32"] == r2["loss_q32"], f"Determinism LOSS_Q32 mismatch: {r1['loss_q32']} != {r2['loss_q32']}"
    assert r1["weight_hash"] == r2["weight_hash"], f"Determinism HASH mismatch: {r1['weight_hash']} != {r2['weight_hash']}"

    ckpt_p = HD_DIR / "tmp_v5_g0_ckpt.bin"
    run_hd_tm_v5(
        ["--arm", "v5_g0_ckpt1", "--ctx-mode", "4gram_slow", "--buckets", "64", "--dim", "4096",
         "--shared-trunk", "1", "--dual-key", "1", "--top-i8", "1", "--top-wmax", "31",
         "--induct", "1", "--train-tokens", "50000", "--epochs", "1", "--seed", "42",
         "--save-ckpt", str(ckpt_p), "--val-bytes", val_bytes],
        pin_core=0,
    )
    rc2, _ = run_hd_tm_v5(
        ["--arm", "v5_g0_ckpt2", "--ctx-mode", "4gram_slow", "--buckets", "64", "--dim", "4096",
         "--shared-trunk", "1", "--dual-key", "1", "--top-i8", "1", "--top-wmax", "31",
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
        "ind_hit": r1["ind_hit"],
        "ind_match": r1["ind_match"],
    }
    print(
        f"[v5 Gate 0.3 PASS] Determinism + 1+1 Ckpt-Resume (B=64 trunk+dual+topi8, 50K x 2ep): "
        f"LOSS_Q32={r1['loss_q32']} (BPB={r1['val_bpb']:.4f}), HASH={r1['weight_hash']} (train={r1['train_ms']}ms)"
    )

    # Gate 0.4: Idle 1-core decode speed across all 5 B=64 arms (k=10 synthetic literals -> ~0.6% fire)
    decode_arms = [
        ("base_B64",  0, 0, 0),
        ("trunk_B64", 1, 0, 0),
        ("dual_B64",  0, 1, 0),
        ("topi8_B64", 0, 0, 1),
        ("all_B64",   1, 1, 1),
    ]
    for name, tr, dk, ti8 in decode_arms:
        rec, _ = run_hd_tm_v5(
            ["--arm", f"v5_g0_dec_{name}", "--ctx-mode", "4gram_slow", "--buckets", "64",
             "--dim", "4096", "--induct", "1",
             "--shared-trunk", str(tr), "--dual-key", str(dk), "--top-i8", str(ti8),
             "--eval-untrained", "--bench-decode-k", "10", "--val-bytes", val_bytes],
            pin_core=0,
        )
        res["decode_1c"][name] = {
            "us_per_tok": rec["us_per_tok"],
            "fire_pct": rec["fire_pct"],
            "mib": rec["mib"],
            "C_active": rec["C_active"],
        }
        print(
            f"[v5 Gate 0.4] 1c idle decode {name:10s} (C_act={rec['C_active']}, {rec['mib']:.2f} MiB, "
            f"Fire={rec['fire_pct']:.2f}%): {rec['us_per_tok']:.2f} us/tok"
        )

    out_p = HD_DIR / "results_v5_gate0.json"
    out_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"[v5 Gate 0 PASS] Saved -> {out_p}")


if __name__ == "__main__":
    main()
