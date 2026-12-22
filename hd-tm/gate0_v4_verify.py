#!/usr/bin/env python3
"""Gate 0 mandatory verification suite for HD-TM v4 (`hd_tm_v4.c`)."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

from run_v4 import run_hd_tm_v4

HD_DIR = Path(__file__).resolve().parent
SRC_V4 = HD_DIR / "hd_tm_v4.c"
LUTS_H = HD_DIR / "hd_luts.h"
BIN_V4 = HD_DIR / "hd_tm_v4"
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
    for p in (SRC_V4, LUTS_H):
        hits = []
        for idx, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if FP_PATTERN.search(line):
                hits.append(f"{p.name}:{idx}: {line.strip()}")
        assert not hits, f"FP=0 grep violation in {p.name}: {hits[:5]}"

    asm = subprocess.run(
        ["objdump", "-d", str(BIN_V4)],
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
    assert not asm_hits, f"FP CPU instructions in {BIN_V4.name}: {asm_hits[:5]}"
    print("[v4 Gate 0.1 PASS] FP=0 strict grep (0 matches) + objdump (0 FP instructions)")
    return {"grep_matches": 0, "fp_asm_instructions": 0}


def main() -> None:
    meta = json.loads(META_JSON.read_text(encoding="utf-8"))
    val_bytes = str(meta["val_bytes"])

    res = {"fp0": check_fp0(), "untrained_ce": {}, "decode_1c": {}}

    # Gate 0.2: Untrained CE sanity + exact footprints across B in {1, 4, 8, 16}
    for B in (1, 4, 8, 16):
        exp_bytes = B * 293888 + 36
        rec, _ = run_hd_tm_v4(
            ["--arm", f"v4_g0_untr_B{B}", "--ctx-mode", "4gram_slow", "--buckets", str(B),
             "--dim", "4096", "--induct", "1", "--eval-untrained", "--val-bytes", val_bytes],
            pin_core=0,
        )
        assert rec["model_bytes"] == exp_bytes, f"B={B}: bytes={rec['model_bytes']} != {exp_bytes}"
        assert 2.879 <= rec["val_bpb"] <= 3.50, f"B={B}: untrained BPB {rec['val_bpb']} out of [2.879, 3.50]"
        res["untrained_ce"][f"B{B}"] = {
            "C_total": rec["C_total"],
            "model_bytes": rec["model_bytes"],
            "mib": rec["mib"],
            "val_bpb": rec["val_bpb"],
        }
        print(f"  [CE/Size OK] B={B:2d} (C_tot={rec['C_total']:5d}): {rec['model_bytes']} B ({rec['mib']:.2f} MiB), untrained BPB={rec['val_bpb']:.4f}")

    # Gate 0.3: Bit-exact determinism + checkpoint 1+1 resume on B=4, 4gram_slow, H1..H4
    det_args = [
        "--arm", "v4_g0_det", "--ctx-mode", "4gram_slow", "--buckets", "4", "--dim", "4096",
        "--induct", "1", "--train-tokens", "50000", "--epochs", "2", "--seed", "42",
        "--val-bytes", val_bytes,
    ]
    r1, _ = run_hd_tm_v4(det_args, pin_core=0)
    r2, _ = run_hd_tm_v4(det_args, pin_core=0)
    assert r1["loss_q32"] == r2["loss_q32"], f"Determinism LOSS_Q32 mismatch: {r1['loss_q32']} != {r2['loss_q32']}"
    assert r1["weight_hash"] == r2["weight_hash"], f"Determinism HASH mismatch: {r1['weight_hash']} != {r2['weight_hash']}"

    ckpt_p = HD_DIR / "tmp_v4_g0_ckpt.bin"
    run_hd_tm_v4(
        ["--arm", "v4_g0_ckpt1", "--ctx-mode", "4gram_slow", "--buckets", "4", "--dim", "4096",
         "--induct", "1", "--train-tokens", "50000", "--epochs", "1", "--seed", "42",
         "--save-ckpt", str(ckpt_p), "--val-bytes", val_bytes],
        pin_core=0,
    )
    rc2, _ = run_hd_tm_v4(
        ["--arm", "v4_g0_ckpt2", "--ctx-mode", "4gram_slow", "--buckets", "4", "--dim", "4096",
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
        f"[v4 Gate 0.3 PASS] Determinism + Ckpt-Resume (B=4 4gram_slow H1..H4 50K x 2ep): "
        f"LOSS_Q32={r1['loss_q32']} (BPB={r1['val_bpb']:.4f}), HASH={r1['weight_hash']} (train={r1['train_ms']}ms)"
    )
    print(f"  [H1..H4 hits on Val-100K] " + " ".join(f"H{h+1}={r1['ind_hit'][h]}/{r1['ind_match'][h]}" for h in range(4)))

    # Gate 0.4: 1-core idle decode speed across B in {4, 8, 16} (C_active=2048)
    for mode in ("2lag", "4gram_slow", "4lag"):
        for B in (4, 8, 16):
            rec, _ = run_hd_tm_v4(
                ["--arm", f"v4_g0_dec_{mode}_B{B}", "--ctx-mode", mode, "--buckets", str(B),
                 "--dim", "4096", "--induct", "1", "--eval-untrained", "--bench-decode-k", "10",
                 "--val-bytes", val_bytes],
                pin_core=0,
            )
            key = f"{mode}_B{B}"
            res["decode_1c"][key] = {"us_per_tok": rec["us_per_tok"], "fire_pct": rec["fire_pct"], "mib": rec["mib"]}
            print(f"[v4 Gate 0.4] 1c decode {mode:10s} B={B:2d} (C_tot={rec['C_total']:5d}, {rec['mib']:.2f} MiB, Fire={rec['fire_pct']:.2f}%): {rec['us_per_tok']:.2f} us/tok")

    out_p = HD_DIR / "results_v4_gate0.json"
    out_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"[v4 Gate 0 PASS] Saved -> {out_p}")


if __name__ == "__main__":
    main()
