#!/usr/bin/env python3
"""Final verification & markdown summary generator for HD-TM v2."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

from run_v2 import run_hd_tm_v2

HD_DIR = Path(__file__).resolve().parent
SRC_V2 = HD_DIR / "hd_tm_v2.c"
LUTS_H = HD_DIR / "hd_luts.h"
BIN_V2 = HD_DIR / "hd_tm_v2"

V1_BEST_BPB = 1.9654
BIGRAM_FLOOR = 1.6857
TARGET_BYTES = 293888

FP_PATTERN = re.compile(r"\b(float|double|exp|log|tanh|sqrt)\b", re.IGNORECASE)
FP_ASM_PATTERN = re.compile(
    r"\b(addss|addsd|subss|subsd|mulss|mulsd|divss|divsd|sqrtss|sqrtsd|"
    r"cvtsi2ss|cvtsi2sd|cvtss2sd|cvtsd2ss|cvtss2si|cvtsd2si|cvttss2si|cvttsd2si|"
    r"ucomiss|ucomisd|comiss|comisd|fmadd|fmsub|fnmadd|fnmsub|"
    r"vaddss|vaddsd|vsubss|vsubsd|vmulss|vmulsd|vdivss|vdivsd|"
    r"vaddps|vaddpd|vsubps|vsubpd|vmulps|vmulpd|vdivps|vdivpd|fld|fstp|fadd|fmul)\b"
)


def verify_fp0() -> dict:
    grep_hits = {}
    for p in (SRC_V2, LUTS_H):
        hits = []
        for idx, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if FP_PATTERN.search(line):
                hits.append(f"{p.name}:{idx}: {line.strip()}")
        grep_hits[p.name] = hits
        assert not hits, f"FP=0 grep failed in {p.name}: {hits[:5]}"

    asm = subprocess.run(
        ["objdump", "-d", str(BIN_V2)],
        cwd=str(HD_DIR),
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    asm_hits = [ln.strip() for ln in asm.splitlines() if FP_ASM_PATTERN.search(ln)]
    assert not asm_hits, f"FP instructions found in {BIN_V2.name}: {asm_hits[:5]}"
    return {"grep_matches": 0, "fp_asm_instructions": 0}


def verify_qgate_cap_determinism() -> dict:
    args = [
        "--arm", "v2_det_qgate_cap",
        "--ctx-mode", "2lag",
        "--dim", "4096",
        "--b0", "512", "--b1", "1536", "--b2", "0",
        "--tol", "0",
        "--q-gate", "1", "--sig-mode", "1", "--vote-mode", "0",
        "--vmul", "16", "--vreg", "4", "--vmul-fine", "18", "--vreg-fine", "2",
        "--w-shift", "1", "--ta-shift", "2", "--w-anneal", "1",
        "--k-mem-crisp", "1", "--k-fgt-crisp", "2", "--k-t2-crisp", "1",
        "--k-nf0", "6", "--k-nf1", "8",
        "--ta-cap0", "4", "--ta-cap1", "8",
        "--train-tokens", "50000", "--epochs", "2", "--seed", "42",
        "--val-bytes", "276519",
    ]
    r1, _ = run_hd_tm_v2(args, pin_core=0)
    r2, _ = run_hd_tm_v2(args, pin_core=0)
    assert r1["loss_q32"] == r2["loss_q32"], f"LOSS_Q32 mismatch: {r1['loss_q32']} != {r2['loss_q32']}"
    assert r1["weight_hash"] == r2["weight_hash"], f"HASH mismatch: {r1['weight_hash']} != {r2['weight_hash']}"
    assert r1["model_bytes"] == TARGET_BYTES
    return {
        "loss_q32": r1["loss_q32"],
        "val_bpb": r1["val_bpb"],
        "weight_hash": r1["weight_hash"],
        "model_bytes": r1["model_bytes"],
        "bit_exact": True,
    }


def main() -> None:
    fp0 = verify_fp0()
    det = verify_qgate_cap_determinism()

    # Load all Gate 2 (6.4M-token) arms
    gate2_arms = [
        # Blueprint Gate 2 Wave A (linear p_upd = T +- vv)
        ("v2_lag0_C2048",           "Wave A: lag0 only (2048/0/0, linear gate)"),
        ("v2_2lag_C2048",           "Wave A: 2lag (768/1280/0, linear gate)"),
        ("v2_3lag_C2048",           "Wave A: 3lag (768/1024/256, linear gate)"),
        ("v2_2lag_slow_C2048",      "Wave A: 2lag_slow (768/1024/256, linear gate)"),
        # Wave B (linear gate, sharper Bank 1 / fine-tier splits)
        ("v2_2lag_512_1536_k57",    "Wave B: 2lag (512/1536, k_nf=5/7, linear)"),
        ("v2_2lag_512_1536_k58_v28","Wave B: 2lag (512/1536, k_nf=5/8, linear)"),
        ("v2_2lag_256_1792_k57",    "Wave B: 2lag (256/1792, k_nf=5/7, linear)"),
        ("v2_2lag_256_1792_k56",    "Wave B: 2lag (256/1792, k_nf=5/6, linear)"),
        # Wave C (calibrated Q12 Bernoulli-Tsetlin q-gate + SIG_LUT_12 + w_anneal)
        ("v2_qg_3lag_512_1152_384", "Wave C: 3lag (512/1152/384, q-gate+anneal)"),
        ("v2_qg_2lag_384_1664_k57", "Wave C: 2lag (384/1664, q-gate+anneal)"),
        ("v2_qg_2lag_512_1536_k58", "Wave C: 2lag (512/1536, k_nf=5/8, q-gate)"),
        ("v2_qg_2lag_512_1536_k57", "Wave C: 2lag (512/1536, k_nf=5/7, q-gate)"),
        # Wave D (q-gate + lateral inhibition ta-cap0/1 + sharp k_nf + w_anneal)
        ("v2_qg_cap48_k69",         "Wave D: 2lag (512/1536, q-gate+cap4/8, k=6/9, 3ep)"),
        ("v2_qg_cap510_k69",        "Wave D: 2lag (512/1536, q-gate+cap5/10, k=6/9, 3ep)"),
        ("v2_qg_cap48_k68",         "Wave D: 2lag (512/1536, q-gate+cap4/8, k=6/8, 3ep)"),
        ("v2_qg_cap48_k68_ep4",     "Wave D: 2lag (512/1536, q-gate+cap4/8, k=6/8, 4ep)"),
    ]

    rows = []
    for arm, note in gate2_arms:
        p = HD_DIR / f"results_{arm}.json"
        assert p.exists(), f"Missing {p}"
        rec = json.loads(p.read_text(encoding="utf-8"))
        assert rec["model_bytes"] == TARGET_BYTES, f"{arm}: model_bytes={rec['model_bytes']} != {TARGET_BYTES}"
        rows.append((rec, note))

    # Also assert all saved v2 JSONs meet exact footprint parity
    all_v2 = sorted(HD_DIR.glob("results_v2_*.json"))
    checked_count = 0
    for p in all_v2:
        if p.name in ("results_v2_gate0.json", "results_v2_summary.json"):
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        assert d["model_bytes"] == TARGET_BYTES, f"{p.name}: model_bytes={d['model_bytes']}"
        checked_count += 1

    print(f"VERIFIED: FP=0 ({fp0['grep_matches']} grep, {fp0['fp_asm_instructions']} FP asm insns)")
    print(f"VERIFIED: q-gate+ta-cap Determinism (50K x 2ep): LOSS_Q32={det['loss_q32']} (BPB={det['val_bpb']:.4f}) HASH={det['weight_hash']}")
    print(f"VERIFIED: Exact footprint parity 293,888 B (287.00 KiB <= 298 KiB) across all {checked_count} saved v2 runs.\n")

    header = "| Arm | KiB | Val-100K BPB | Δ vs v1 | Gap vs 1.6857 | 1c us/tok | Fire% | Polar |"
    sep    = "|---|---:|---:|---:|---:|---:|---:|---:|"
    print(header)
    print(sep)
    print(f"| `v1 best` (`C=1024, L=16, int4`) | 287.50 | 1.9654 | +0.0000 | +0.2797 | 7.40 | 0.93% | 124.83 |")
    print(f"| `Smoothed Bigram` (Dirichlet α=0.05) | — | 1.6857 | -0.2797 | 0.0000 | — | — | — |")
    for rec, _ in rows:
        bpb = rec["val_bpb"]
        dv1 = bpb - V1_BEST_BPB
        gbg = bpb - BIGRAM_FLOOR
        print(
            f"| `{rec['arm']}` | {rec['kib']:.2f} | {bpb:.4f} | {dv1:+.4f} | {gbg:+.4f} | "
            f"{rec['us_per_tok']:.2f} | {rec['fire_pct']:.2f}% | {rec['polar']:.2f} |"
        )

    summary = {
        "fp0": fp0,
        "determinism_qgate_cap": det,
        "footprint_bytes_verified": TARGET_BYTES,
        "v2_runs_verified": checked_count,
        "v1_best_bpb": V1_BEST_BPB,
        "smoothed_bigram_bpb": BIGRAM_FLOOR,
        "best_3ep": next(r for r, _ in rows if r["arm"] == "v2_qg_cap48_k68"),
        "best_overall": next(r for r, _ in rows if r["arm"] == "v2_qg_cap48_k68_ep4"),
        "gate2_table": [
            {
                "arm": r["arm"],
                "note": note,
                "ctx_mode": r["ctx_mode"],
                "banks": [r["b0"], r["b1"], r["b2"]],
                "epochs": r["epochs"],
                "kib": r["kib"],
                "val_bpb": r["val_bpb"],
                "coarse_bpb": r["coarse_bpb"],
                "fine_bpb": r["fine_bpb"],
                "delta_vs_v1": round(r["val_bpb"] - V1_BEST_BPB, 4),
                "gap_vs_bigram": round(r["val_bpb"] - BIGRAM_FLOOR, 4),
                "us_per_tok": r["us_per_tok"],
                "fire_pct": r["fire_pct"],
                "polar": r["polar"],
                "weight_hash": r["weight_hash"],
            }
            for r, note in rows
        ],
    }
    out_p = HD_DIR / "results_v2_summary.json"
    out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved -> {out_p}")


if __name__ == "__main__":
    main()
