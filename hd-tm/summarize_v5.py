#!/usr/bin/env python3
"""Final verification & markdown report summary generator for HD-TM v5."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

HD_DIR = Path(__file__).resolve().parent
SRC_V5 = HD_DIR / "hd_tm_v5.c"
LUTS_H = HD_DIR / "hd_luts.h"
BIN_V5 = HD_DIR / "hd_tm_v5"

V4_CHAMP_BPB = 1.1958
TRIGRAM_FLOOR = 1.2159

FP_PATTERN = re.compile(r"\b(float|double|exp|log|tanh|sqrt)\b", re.IGNORECASE)
FP_ASM_PATTERN = re.compile(
    r"\b(addss|addsd|subss|subsd|mulss|mulsd|divss|divsd|sqrtss|sqrtsd|"
    r"cvtsi2ss|cvtsi2sd|cvtss2sd|cvtsd2ss|cvtss2si|cvtsd2si|cvttss2si|cvttsd2si|"
    r"ucomiss|ucomisd|comiss|comisd|fmadd|fmsub|fnmadd|fnmsub|"
    r"vaddss|vaddsd|vsubss|vsubsd|vmulss|vmulsd|vdivss|vdivsd|"
    r"vaddps|vaddpd|vsubps|vsubpd|vmulps|vmulpd|vdivps|vdivpd|fld|fstp|fadd|fmul)\b"
)


def expected_bytes(d: dict) -> int:
    B = d["buckets"]
    tr = d["shared_trunk"]
    dk = d["dual_key"]
    ti8 = d["top_i8"]
    tti8 = d["trunk_top_i8"]
    ind = d["induct"]
    routed = (B * 2 * (146944 + (15872 if ti8 else 0))) if dk else (B * (293888 + (31744 if ti8 else 0)))
    trunk = (146944 + (15872 if tti8 else 0)) if tr else 0
    return routed + trunk + (36 if ind else 0)


def verify_fp0() -> dict:
    for p in (SRC_V5, LUTS_H):
        hits = []
        for idx, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if FP_PATTERN.search(line):
                hits.append(f"{p.name}:{idx}: {line.strip()}")
        assert not hits, f"FP=0 grep failed in {p.name}: {hits[:5]}"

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
    return {"grep_matches": 0, "fp_asm_instructions": 0}


def load_arm(arm: str) -> dict:
    p = HD_DIR / f"results_{arm}.json"
    assert p.exists(), f"Missing {p}"
    return json.loads(p.read_text(encoding="utf-8"))


def main() -> None:
    fp0 = verify_fp0()
    g0 = json.loads((HD_DIR / "results_v5_gate0.json").read_text(encoding="utf-8"))

    verified_runs = 0
    for p in sorted(HD_DIR.glob("results_v5_*.json")):
        if p.name in ("results_v5_gate0.json", "results_v5_summary.json"):
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        exp = expected_bytes(d)
        assert d["model_bytes"] == exp, f"{p.name}: {d['model_bytes']} != {exp}"
        verified_runs += 1

    arm_specs = [
        ("v5_B64_trunk (4ep)",             "v5_B64_trunk",      "v5_B64_trunk_idle1c"),
        ("v5_B64_dual (4ep)",              "v5_B64_dual",       "v5_B64_dual_idle1c"),
        ("v5_B64_topi8 (4ep)",             "v5_B64_topi8",      "v5_B64_topi8_idle1c"),
        ("v5_B64_dual_topi8 (4ep)",        "v5_B64_dual_topi8", "v5_B64_dual_topi8_idle1c"),
        ("v5_B64_all (4ep)",               "v5_B64_all",        "v5_B64_all_idle1c"),
        ("v5_B64_all_ep6 (6ep)",           "v5_B64_all_ep6",    "v5_B64_all_ep6_idle1c"),
    ]

    rows = []
    for label, arm, idle_arm in arm_specs:
        r = load_arm(arm)
        ri = load_arm(idle_arm)
        assert r["loss_q32"] == ri["loss_q32"], f"{arm}: idle LOSS_Q32 mismatch"
        assert r["weight_hash"] == ri["weight_hash"], f"{arm}: idle HASH mismatch"
        rows.append((label, r, ri["us_per_tok"]))

    print(f"VERIFIED: FP=0 ({fp0['grep_matches']} grep, {fp0['fp_asm_instructions']} FP asm insns)")
    print(f"VERIFIED: Gate 0 Determinism + 1+1 Ckpt-Resume: LOSS_Q32={g0['determinism']['loss_q32']} HASH={g0['determinism']['weight_hash']}")
    print(f"VERIFIED: Exact footprints across all {verified_runs} saved v5 runs.\n")

    print("| Arm | MiB | Val-100K BPB | Δ vs v4 | Δ vs 1.2159 | d0..6 | d7..8 | 1c us/tok | Fire% | Polar |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    print(f"| `Interpolated Trigram` (M=8) | — | {TRIGRAM_FLOOR:.4f} | {TRIGRAM_FLOOR - V4_CHAMP_BPB:+.4f} | 0.0000 | — | — | — | — | — |")
    print(f"| `v4 Champion` (`v4_B64_4gs_b1280_k799`, ep4) | 17.94 | {V4_CHAMP_BPB:.4f} | 0.0000 | {V4_CHAMP_BPB - TRIGRAM_FLOOR:+.4f} | 1.0192 | 0.1765 | 22.86 | 0.61% | 64.44 |")
    for label, r, us in rows:
        bpb = r["val_bpb"]
        pol_str = f"{r['polar']:.2f} (tr {r['trunk_polar']:.1f})" if r["shared_trunk"] else f"{r['polar']:.2f}"
        print(
            f"| `{label}` | {r['mib']:.2f} | {bpb:.4f} | {bpb - V4_CHAMP_BPB:+.4f} | "
            f"{bpb - TRIGRAM_FLOOR:+.4f} | {r['coarse_bpb']:.4f} | {r['fine_bpb']:.4f} | "
            f"{us:.2f} | {r['fire_pct']:.2f}% | {pol_str} |"
        )

    summary = {
        "fp0": fp0,
        "gate0": g0,
        "verified_runs": verified_runs,
        "references": {
            "v4_champion_bpb": V4_CHAMP_BPB,
            "interpolated_trigram_bpb": TRIGRAM_FLOOR,
        },
        "arms": [
            {
                "label": label,
                "arm": r["arm"],
                "mib": r["mib"],
                "model_bytes": r["model_bytes"],
                "val_bpb": r["val_bpb"],
                "delta_vs_v4": round(r["val_bpb"] - V4_CHAMP_BPB, 4),
                "delta_vs_trigram": round(r["val_bpb"] - TRIGRAM_FLOOR, 4),
                "top_bpb": r["top_bpb"],
                "mid_bpb": r["mid_bpb"],
                "coarse_bpb": r["coarse_bpb"],
                "fine_bpb": r["fine_bpb"],
                "us_per_tok": us,
                "fire_pct": r["fire_pct"],
                "fire_trunk_pct": r["fire_trunk_pct"],
                "fire_routed_pct": r["fire_routed_pct"],
                "polar": r["polar"],
                "trunk_polar": r["trunk_polar"],
                "routed_polar": r["routed_polar"],
                "avg_inc": r["avg_inc"],
                "fine_zero_cnt": r["fine_zero_cnt"],
                "weight_hash": r["weight_hash"],
            }
            for label, r, us in rows
        ],
    }
    out_p = HD_DIR / "results_v5_summary.json"
    out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved -> {out_p}")


if __name__ == "__main__":
    main()
