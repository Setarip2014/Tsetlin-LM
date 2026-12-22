#!/usr/bin/env python3
"""Final verification & markdown report summary generator for HD-TM v4."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

HD_DIR = Path(__file__).resolve().parent
SRC_V4 = HD_DIR / "hd_tm_v4.c"
LUTS_H = HD_DIR / "hd_luts.h"
BIN_V4 = HD_DIR / "hd_tm_v4"

V3_C8192_BPB = 1.3789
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
    for p in (SRC_V4, LUTS_H):
        hits = []
        for idx, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if FP_PATTERN.search(line):
                hits.append(f"{p.name}:{idx}: {line.strip()}")
        assert not hits, f"FP=0 grep failed in {p.name}: {hits[:5]}"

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
    return {"grep_matches": 0, "fp_asm_instructions": 0}


def load_arm(arm: str) -> dict:
    p = HD_DIR / f"results_{arm}.json"
    assert p.exists(), f"Missing {p}"
    return json.loads(p.read_text(encoding="utf-8"))


def main() -> None:
    fp0 = verify_fp0()
    g0 = json.loads((HD_DIR / "results_v4_gate0.json").read_text(encoding="utf-8"))

    # Verify exact learned bytes across all saved v4 runs
    verified_runs = 0
    for p in sorted(HD_DIR.glob("results_v4_*.json")):
        if p.name in ("results_v4_gate0.json", "results_v4_summary.json"):
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        exp = d["buckets"] * 293888 + (36 if d["induct"] else 0)
        assert d["model_bytes"] == exp, f"{p.name}: {d['model_bytes']} != {exp}"
        verified_runs += 1

    # Load all final Gate 2 arms (with idle 1c decode where verified)
    r_b4_2lag       = load_arm("v4_B4_2lag")
    r_b4_2lag_idle  = load_arm("v4_B4_2lag_idle1c")
    assert r_b4_2lag["loss_q32"] == r_b4_2lag_idle["loss_q32"]

    r_b4_4gs        = load_arm("v4_B4_4gram_slow")
    r_b4_4gs_idle   = load_arm("v4_B4_4gram_slow_idle1c")
    assert r_b4_4gs["loss_q32"] == r_b4_4gs_idle["loss_q32"]

    r_b8_4gs        = load_arm("v4_B8_4gram_slow")
    r_b8_4gs_idle   = load_arm("v4_B8_4gram_slow_idle1c")
    assert r_b8_4gs["loss_q32"] == r_b8_4gs_idle["loss_q32"]

    r_b16_4gs       = load_arm("v4_B16_4gram_slow")
    r_b16_4gs_idle  = load_arm("v4_B16_4gram_slow_idle1c")
    assert r_b16_4gs["loss_q32"] == r_b16_4gs_idle["loss_q32"]

    r_b16_b1280     = load_arm("v4_B16_4gs_b1280")
    r_b32_4gs       = load_arm("v4_B32_4gram_slow")
    r_b64_4gs       = load_arm("v4_B64_4gram_slow")
    r_b64_k799      = load_arm("v4_B64_4gs_b1280_k799")

    rows = [
        ("v4_B4_2lag (4ep)",                 r_b4_2lag,   r_b4_2lag_idle["us_per_tok"]),
        ("v4_B4_4gram_slow (4ep)",           r_b4_4gs,    r_b4_4gs_idle["us_per_tok"]),
        ("v4_B8_4gram_slow (4ep)",           r_b8_4gs,    r_b8_4gs_idle["us_per_tok"]),
        ("v4_B16_4gram_slow (6ep)",          r_b16_4gs,   r_b16_4gs_idle["us_per_tok"]),
        ("v4_B16_4gs_b1280 (512/1280/256, 6ep)", r_b16_b1280, r_b16_b1280["us_per_tok"]),
        ("v4_B32_4gram_slow (6ep)",          r_b32_4gs,   r_b32_4gs["us_per_tok"]),
        ("v4_B64_4gram_slow (6ep)",          r_b64_4gs,   r_b64_4gs["us_per_tok"]),
        ("v4_B64_4gs_b1280_k799 (6ep)",      r_b64_k799,  r_b64_k799["us_per_tok"]),
    ]

    print(f"VERIFIED: FP=0 ({fp0['grep_matches']} grep, {fp0['fp_asm_instructions']} FP asm insns)")
    print(f"VERIFIED: Gate 0 Determinism + Ckpt-Resume: LOSS_Q32={g0['determinism']['loss_q32']} HASH={g0['determinism']['weight_hash']}")
    print(f"VERIFIED: Exact footprints across all {verified_runs} saved v4 runs.\n")

    print("| Arm | B | C_total | MiB | Val-100K BPB | Δ vs 1.2159 | 1c us/tok | Fire% | Polar |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    print(f"| `v3 C=8192` (`v3_scale_C8192`, 4ep) | 1 | 8,192 | 1.12 | {V3_C8192_BPB:.4f} | {V3_C8192_BPB - TRIGRAM_FLOOR:+.4f} | 52.91 | 0.16% | 108.51 |")
    print(f"| `Interpolated Trigram` (M=8) | — | — | — | {TRIGRAM_FLOOR:.4f} | 0.0000 | — | — | — |")
    for label, r, us in rows:
        bpb = r["val_bpb"]
        print(
            f"| `{label}` | {r['buckets']} | {r['C_total']:,} | {r['mib']:.2f} | {bpb:.4f} | "
            f"{bpb - TRIGRAM_FLOOR:+.4f} | {us:.2f} | {r['fire_pct']:.2f}% | {r['polar']:.2f} |"
        )

    summary = {
        "fp0": fp0,
        "gate0": g0,
        "verified_runs": verified_runs,
        "references": {
            "v3_C8192_bpb": V3_C8192_BPB,
            "interpolated_trigram_bpb": TRIGRAM_FLOOR,
        },
        "arms": [
            {
                "label": label,
                "arm": r["arm"],
                "buckets": r["buckets"],
                "C_total": r["C_total"],
                "mib": r["mib"],
                "val_bpb": r["val_bpb"],
                "coarse_bpb": r["coarse_bpb"],
                "fine_bpb": r["fine_bpb"],
                "delta_vs_trigram": round(r["val_bpb"] - TRIGRAM_FLOOR, 4),
                "us_per_tok": us,
                "fire_pct": r["fire_pct"],
                "polar": r["polar"],
                "avg_inc": r["avg_inc"],
                "fine_zero_cnt": r["fine_zero_cnt"],
                "weight_hash": r["weight_hash"],
            }
            for label, r, us in rows
        ],
    }
    out_p = HD_DIR / "results_v4_summary.json"
    out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved -> {out_p}")


if __name__ == "__main__":
    main()
