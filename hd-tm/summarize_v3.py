#!/usr/bin/env python3
"""Final verification & dual-table markdown summary generator for HD-TM v3."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

HD_DIR = Path(__file__).resolve().parent
SRC_V3 = HD_DIR / "hd_tm_v3.c"
LUTS_H = HD_DIR / "hd_luts.h"
BIN_V3 = HD_DIR / "hd_tm_v3"

V1_BEST_BPB = 1.9654
V2_BEST_BPB = 1.6692
BIGRAM_FLOOR = 1.6857
TRIGRAM_FLOOR = 1.2159

FP_PATTERN = re.compile(r"\b(float|double|exp|log|tanh|sqrt)\b", re.IGNORECASE)
FP_ASM_PATTERN = re.compile(
    r"\b(addss|addsd|subss|subsd|mulss|mulsd|divss|divsd|sqrtss|sqrtsd|"
    r"cvtsi2ss|cvtsi2sd|cvtss2sd|cvtsd2ss|cvtss2si|cvtsd2si|cvttss2si|cvttsd2si|"
    r"ucomiss|ucomisd|comiss|comisd|fmadd|fmsub|fnmadd|fnmsub|"
    r"vaddss|vaddsd|vsubss|vsubsd|vmulss|vmulsd|vdivss|vdivsd|"
    r"vaddps|vaddpd|vsubps|vsubpd|vmulps|vmulpd|vdivps|vdivpd|fld|fstp|fadd|fmul)\b"
)


def verify_fp0() -> dict:
    for p in (SRC_V3, LUTS_H):
        hits = []
        for idx, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if FP_PATTERN.search(line):
                hits.append(f"{p.name}:{idx}: {line.strip()}")
        assert not hits, f"FP=0 grep failed in {p.name}: {hits[:5]}"

    asm = subprocess.run(
        ["objdump", "-d", str(BIN_V3)],
        cwd=str(HD_DIR),
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    asm_hits = [ln.strip() for ln in asm.splitlines() if FP_ASM_PATTERN.search(ln)]
    assert not asm_hits, f"FP instructions found in {BIN_V3.name}: {asm_hits[:5]}"
    return {"grep_matches": 0, "fp_asm_instructions": 0}


def load_arm(arm: str) -> dict:
    p = HD_DIR / f"results_{arm}.json"
    assert p.exists(), f"Missing {p}"
    return json.loads(p.read_text(encoding="utf-8"))


def main() -> None:
    fp0 = verify_fp0()
    g0 = json.loads((HD_DIR / "results_v3_gate0.json").read_text(encoding="utf-8"))

    # Verify footprints across all saved v3 JSONs
    expected_bytes = {
        (2048, 0): 293888,
        (2048, 1): 293915,
        (4096, 0): 587776,
        (4096, 1): 587803,
        (8192, 0): 1175552,
        (8192, 1): 1175579,
    }
    verified_runs = 0
    for p in sorted(HD_DIR.glob("results_v3_*.json")):
        if p.name in ("results_v3_gate0.json", "results_v3_summary.json"):
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        exp = expected_bytes[(d["C"], d["induct"])]
        assert d["model_bytes"] == exp, f"{p.name}: {d['model_bytes']} != {exp}"
        verified_runs += 1

    # Load Gate 2 (<= 298 KiB) arms
    r_2lag      = load_arm("v3_2lag_induct")
    r_2lag_idle = load_arm("v3_2lag_induct_idle1c")
    assert r_2lag["loss_q32"] == r_2lag_idle["loss_q32"]
    assert r_2lag["weight_hash"] == r_2lag_idle["weight_hash"]
    r_2lag_k69  = load_arm("v3_2lag_induct_k69")
    r_3lag      = load_arm("v3_3lag_induct")
    r_2lag_slow = load_arm("v3_2lag_slow_induct")
    r_2lag_ep6  = load_arm("v3_2lag_induct_ep6")

    # Load Gate 3 scaling arms
    r_c4096 = load_arm("v3_scale_C4096")
    r_c8192 = load_arm("v3_scale_C8192")

    # Check <= 298 KiB on all Gate 2 arms
    for r in (r_2lag, r_2lag_k69, r_3lag, r_2lag_slow, r_2lag_ep6):
        assert r["model_bytes"] == 293915 and r["model_bytes"] <= 298 * 1024

    print(f"VERIFIED: FP=0 ({fp0['grep_matches']} grep, {fp0['fp_asm_instructions']} FP asm insns)")
    print(f"VERIFIED: Gate 0 Determinism + Ckpt-Resume: LOSS_Q32={g0['determinism']['loss_q32']} HASH={g0['determinism']['weight_hash']}")
    print(f"VERIFIED: Exact footprints across all {verified_runs} saved v3 runs.\n")

    print("### Table 1: Strict `<= 298 KiB` Champions (TinyStories BPE-512 Val-100K, `6.4M` Train Tokens)")
    print("| Arm | KiB | Val-100K BPB | Δ vs v2 | Gap vs Trigram 1.2159 | 1c us/tok | Fire% | Polar |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    print(f"| `v2 best` (`v2_qg_cap48_k68_ep4`, 4ep) | 287.00 | {V2_BEST_BPB:.4f} | +0.0000 | {V2_BEST_BPB - TRIGRAM_FLOOR:+.4f} | 13.84 | 0.43% | 122.01 |")
    t1_rows = [
        ("v3_2lag_induct (4ep, idle 1c)", r_2lag, r_2lag_idle["us_per_tok"]),
        ("v3_2lag_induct_k69 (4ep, k_nf=6/9)", r_2lag_k69, r_2lag_k69["us_per_tok"]),
        ("v3_3lag_induct (4ep, ta_cap2=6)", r_3lag, r_3lag["us_per_tok"]),
        ("v3_2lag_slow_induct (4ep, ta_cap2=4)", r_2lag_slow, r_2lag_slow["us_per_tok"]),
        ("v3_2lag_induct_ep6 (6ep)", r_2lag_ep6, r_2lag_ep6["us_per_tok"]),
    ]
    for label, r, us in t1_rows:
        bpb = r["val_bpb"]
        print(
            f"| `{label}` | {r['kib']:.2f} | {bpb:.4f} | {bpb - V2_BEST_BPB:+.4f} | "
            f"{bpb - TRIGRAM_FLOOR:+.4f} | {us:.2f} | {r['fire_pct']:.2f}% | {r['polar']:.2f} |"
        )

    print("\n### Table 2: Capacity Scaling Curve (`C = 1024 -> 2048 -> 4096 -> 8192`)")
    print("| Arm / Pool `C` | KiB | Val-100K BPB | Δ per 2× | Gap vs Trigram 1.2159 | 1c us/tok | Fire% | AvgInc |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    scale_rows = [
        ("`C = 1024` (v1 best, no induct)", 287.50, V1_BEST_BPB, None, 7.40, 0.93, 9.75),
        ("`C = 2048` (`v3_2lag_induct`, 4ep)", r_2lag["kib"], r_2lag["val_bpb"], r_2lag["val_bpb"] - V1_BEST_BPB, r_2lag_idle["us_per_tok"], r_2lag["fire_pct"], r_2lag["avg_inc"]),
        ("`C = 4096` (`v3_scale_C4096`, 4ep)", r_c4096["kib"], r_c4096["val_bpb"], r_c4096["val_bpb"] - r_2lag["val_bpb"], r_c4096["us_per_tok"], r_c4096["fire_pct"], r_c4096["avg_inc"]),
        ("`C = 8192` (`v3_scale_C8192`, 4ep)", r_c8192["kib"], r_c8192["val_bpb"], r_c8192["val_bpb"] - r_c4096["val_bpb"], r_c8192["us_per_tok"], r_c8192["fire_pct"], r_c8192["avg_inc"]),
    ]
    for label, kib, bpb, d2x, us, fire, ainc in scale_rows:
        d_str = "—" if d2x is None else f"{d2x:+.4f}"
        print(
            f"| {label} | {kib:.2f} | {bpb:.4f} | {d_str} | {bpb - TRIGRAM_FLOOR:+.4f} | "
            f"{us:.2f} | {fire:.2f}% | {ainc:.2f} |"
        )

    summary = {
        "fp0": fp0,
        "gate0": g0,
        "verified_runs": verified_runs,
        "references": {
            "v1_best_bpb": V1_BEST_BPB,
            "v2_best_bpb": V2_BEST_BPB,
            "smoothed_bigram_bpb": BIGRAM_FLOOR,
            "interpolated_trigram_bpb": TRIGRAM_FLOOR,
        },
        "table1_edge_298kib": [
            {
                "arm": r["arm"],
                "kib": r["kib"],
                "val_bpb": r["val_bpb"],
                "coarse_bpb": r["coarse_bpb"],
                "fine_bpb": r["fine_bpb"],
                "delta_vs_v2": round(r["val_bpb"] - V2_BEST_BPB, 4),
                "gap_vs_trigram": round(r["val_bpb"] - TRIGRAM_FLOOR, 4),
                "us_per_tok": us,
                "fire_pct": r["fire_pct"],
                "polar": r["polar"],
                "wh": r["wh"],
                "weight_hash": r["weight_hash"],
            }
            for _, r, us in t1_rows
        ],
        "table2_scaling_curve": [
            {"label": label, "kib": kib, "val_bpb": bpb, "delta_per_2x": None if d2x is None else round(d2x, 4), "us_per_tok": us, "fire_pct": fire, "avg_inc": ainc}
            for label, kib, bpb, d2x, us, fire, ainc in scale_rows
        ],
    }
    out_p = HD_DIR / "results_v3_summary.json"
    out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved -> {out_p}")


if __name__ == "__main__":
    main()
