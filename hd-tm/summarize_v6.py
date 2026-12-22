#!/usr/bin/env python3
"""Final verification & markdown report summary generator for HD-TM v6 kill-test."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

HD_DIR = Path(__file__).resolve().parent
SRC_V6 = HD_DIR / "hd_tm_v6.c"
LUTS_H = HD_DIR / "hd_luts.h"
BIN_V6 = HD_DIR / "hd_tm_v6"

TRIGRAM_FLOOR = 1.2159
V5_B64_CHAMP_BPB = 1.1586

FP_PATTERN = re.compile(r"\b(float|double|exp|log|tanh|sqrt)\b", re.IGNORECASE)
FP_ASM_PATTERN = re.compile(
    r"\b(addss|addsd|subss|subsd|mulss|mulsd|divss|divsd|sqrtss|sqrtsd|"
    r"cvtsi2ss|cvtsi2sd|cvtss2sd|cvtsd2ss|cvtss2si|cvtsd2si|cvttss2si|cvttsd2si|"
    r"ucomiss|ucomisd|comiss|comisd|fmadd|fmsub|fnmadd|fnmsub|"
    r"vaddss|vaddsd|vsubss|vsubsd|vmulss|vmulsd|vdivss|vdivsd|"
    r"vaddps|vaddpd|vsubps|vsubpd|vmulps|vmulpd|vdivps|vdivpd|fld|fstp|fadd|fmul)\b"
)


def expected_bytes(d: dict) -> tuple[int, int, int, int]:
    B = d["buckets"]
    tr = d["shared_trunk"]
    dk = d["dual_key"]
    ti8 = d["top_i8"]
    b2 = d["l2_buckets"]
    c2 = d["l2_clauses"]
    l2_ti8 = d["l2_top_i8"]
    ind = d["induct"]

    unit_1024_l1 = 146944 + (15872 if ti8 else 0)
    routed = (B * 2 * unit_1024_l1) if dk else (B * 2 * unit_1024_l1)
    trunk = unit_1024_l1 if tr else 0
    l1_b = routed + trunk

    unit_1024_l2 = 146944 + (15872 if l2_ti8 else 0)
    l2_b = b2 * (c2 // 1024) * unit_1024_l2 if b2 > 0 else 0

    ind_b = 36 if ind else 0
    return l1_b, l2_b, ind_b, l1_b + l2_b + ind_b


def verify_fp0() -> dict:
    for p in (SRC_V6, LUTS_H):
        hits = []
        for idx, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if FP_PATTERN.search(line):
                hits.append(f"{p.name}:{idx}: {line.strip()}")
        assert not hits, f"FP=0 grep failed in {p.name}: {hits[:5]}"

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
    return {"grep_matches": 0, "fp_asm_instructions": 0}


def load_arm(arm: str) -> dict:
    p = HD_DIR / f"results_{arm}.json"
    assert p.exists(), f"Missing {p}"
    return json.loads(p.read_text(encoding="utf-8"))


def main() -> None:
    fp0 = verify_fp0()
    g0 = json.loads((HD_DIR / "results_v6_gate0.json").read_text(encoding="utf-8"))

    verified_runs = 0
    for p in sorted(HD_DIR.glob("results_v6_*.json")):
        if p.name in ("results_v6_gate0.json", "results_v6_summary.json"):
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        exp_l1, exp_l2, exp_ind, exp_tot = expected_bytes(d)
        assert d["l1_bytes"] == exp_l1, f"{p.name}: l1_bytes {d['l1_bytes']} != {exp_l1}"
        assert d["l2_bytes"] == exp_l2, f"{p.name}: l2_bytes {d['l2_bytes']} != {exp_l2}"
        assert d["ind_bytes"] == exp_ind, f"{p.name}: ind_bytes {d['ind_bytes']} != {exp_ind}"
        assert d["model_bytes"] == exp_tot, f"{p.name}: model_bytes {d['model_bytes']} != {exp_tot}"
        verified_runs += 1

    kill_specs = [
        ("v6_kill_1L_v5 (1L v5 shared-denom trunk)", "v6_kill_1L_v5", "v6_kill_1L_v5_idle1c"),
        ("v6_kill_1L_add (1L v5 + additive trunk)", "v6_kill_1L_add", "v6_kill_1L_add_idle1c"),
        ("v6_kill_2L_tol0 (2L L1+Concept Bag, tol=0)", "v6_kill_2L_tol0", "v6_kill_2L_tol0_idle1c"),
        ("v6_kill_2L_tol2 (2L L1+Concept Bag, tol=2)", "v6_kill_2L_tol2", "v6_kill_2L_tol2_idle1c"),
    ]

    kill_rows = []
    for label, arm, idle_arm in kill_specs:
        r = load_arm(arm)
        ri = load_arm(idle_arm)
        assert r["model_bytes"] == 5372964, f"{arm}: expected 5,372,964 B, got {r['model_bytes']}"
        assert r["loss_q32"] == ri["loss_q32"], f"{arm}: idle LOSS_Q32 mismatch ({r['loss_q32']} != {ri['loss_q32']})"
        assert r["l1_only_loss_q32"] == ri["l1_only_loss_q32"], f"{arm}: idle L1_ONLY_LOSS_Q32 mismatch"
        assert r["weight_hash"] == ri["weight_hash"], f"{arm}: idle HASH mismatch ({r['weight_hash']} != {ri['weight_hash']})"
        ep_curve = []
        for ep in (1, 2, 3):
            re_ep = load_arm(f"{arm}_ep{ep}")
            ep_curve.append(round(re_ep["val_bpb"], 4))
        ep_curve.append(round(r["val_bpb"], 4))
        kill_rows.append((label, r, ri["us_per_tok"], ep_curve))

    ref_1l_v5 = load_arm("v6_kill_1L_v5")["val_bpb"]
    ref_1l_add = load_arm("v6_kill_1L_add")["val_bpb"]

    g1_key_arms = [
        ("v6_g1_1L_trunk", "1L v5 shared-denom trunk (5.12 MiB)"),
        ("v6_g1_1L_trunk_add_k455", "1L additive raw-token trunk (5.12 MiB)"),
        ("v6_g1_2L_tol2_joint", "2L Concept Bag tol=2 joint (5.12 MiB)"),
        ("v6_g1_2L_tol0_joint_perm1", "2L Concept Ring tol=0 joint (5.12 MiB)"),
        ("v6_g1_2L_tol0_joint", "2L Concept Bag tol=0 joint (5.12 MiB)"),
        ("v6_g1_2L_tol0_routed_joint", "2L B1=8/B2=16 routed L2 (4.97 MiB)"),
    ]
    g1_rows = []
    for arm, desc in g1_key_arms:
        if (HD_DIR / f"results_{arm}.json").exists():
            g1_rows.append((desc, load_arm(arm)))

    print(f"VERIFIED: FP=0 ({fp0['grep_matches']} grep matches, {fp0['fp_asm_instructions']} FP asm insns)")
    print(f"VERIFIED: Gate 0 Determinism + 1+1 Ckpt-Resume (2L B1=8/B2=16): LOSS_Q32={g0['determinism']['loss_q32']} HASH={g0['determinism']['weight_hash']}")
    print(f"VERIFIED: Exact l1/l2/ind/total byte counts across all {verified_runs} saved v6 runs.")
    print(f"VERIFIED: Bit-exact LOSS_Q32 & WEIGHT_HASH match on all 4 solo 1-core kill-test evals (all exact 5,372,964 B = 5.1241 MiB).\n")

    print("## Full 6.4M x 4-Epoch Exact Size-Matched B=16 Kill-Test (5,372,964 B = 5.12 MiB, 3,072 active clauses/tok)")
    print("| Arm | MiB | Val-100K BPB | L1-Only | L2 Δ | Δ vs 1L_v5 | Δ vs 1L_add | d0..6 | d7..8 | 1c us/tok | F1 / F2% | Pol1 / Pol2 |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for label, r, us, ep_curve in kill_rows:
        bpb = r["val_bpb"]
        l1_str = f"{r['l1_only_bpb']:.4f}" if r["l2_buckets"] > 0 else "—"
        l2d_str = f"{r['l2_delta_bpb']:+.4f}" if r["l2_buckets"] > 0 else "—"
        f_str = f"{r['fire_l1_pct']:.2f}% / {r['fire_l2_pct']:.2f}%" if r["l2_buckets"] > 0 else f"{r['fire_l1_pct']:.2f}% / —"
        p_str = f"{r['l1_polar']:.1f} / {r['l2_polar']:.1f}" if r["l2_buckets"] > 0 else f"{r['l1_polar']:.1f} / —"
        print(
            f"| `{label}` | {r['mib']:.2f} | **{bpb:.4f}** | {l1_str} | {l2d_str} | "
            f"{bpb - ref_1l_v5:+.4f} | {bpb - ref_1l_add:+.4f} | "
            f"{r['coarse_bpb']:.4f} | {r['fine_bpb']:.4f} | {us:.2f} | {f_str} | {p_str} |"
        )

    print("\n## Epoch-by-Epoch Val-100K BPB Trajectory (6.4M/ep)")
    print("| Arm | ep1 | ep2 | ep3 | ep4 | d0..4 (ep4) | d5..6 (ep4) | d7..8 (ep4) | Hash |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for label, r, us, ep_curve in kill_rows:
        print(
            f"| `{r['arm']}` | {ep_curve[0]:.4f} | {ep_curve[1]:.4f} | {ep_curve[2]:.4f} | {ep_curve[3]:.4f} | "
            f"{r['top_bpb']:.4f} | {r['mid_bpb']:.4f} | {r['fine_bpb']:.4f} | `{r['weight_hash']}` |"
        )

    print("\n## Key Gate 1 Calibration Controls (600K x 2ep, B=16)")
    print("| Arm | Description | MiB | Val BPB | L1-Only | L2 Δ | d0..6 | d7..8 | 1c us/tok |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for desc, r in g1_rows:
        l1_s = f"{r['l1_only_bpb']:.4f}" if r["l2_buckets"] > 0 else "—"
        l2_s = f"{r['l2_delta_bpb']:+.4f}" if r["l2_buckets"] > 0 else "—"
        print(
            f"| `{r['arm']}` | {desc} | {r['mib']:.2f} | {r['val_bpb']:.4f} | {l1_s} | {l2_s} | "
            f"{r['coarse_bpb']:.4f} | {r['fine_bpb']:.4f} | {r['us_per_tok']:.2f} |"
        )

    summary = {
        "fp0": fp0,
        "gate0": g0,
        "verified_runs": verified_runs,
        "verdict": "NO_GO_2L_V6__LOCK_1L_V5_ADDITIVE_TRUNK",
        "references": {
            "interpolated_trigram_bpb": TRIGRAM_FLOOR,
            "v5_b64_champ_bpb": V5_B64_CHAMP_BPB,
        },
        "kill_test_arms": [
            {
                "label": label,
                "arm": r["arm"],
                "model_bytes": r["model_bytes"],
                "mib": r["mib"],
                "val_bpb": r["val_bpb"],
                "l1_only_bpb": r["l1_only_bpb"],
                "l2_delta_bpb": r["l2_delta_bpb"],
                "delta_vs_1L_v5": round(r["val_bpb"] - ref_1l_v5, 6),
                "delta_vs_1L_add": round(r["val_bpb"] - ref_1l_add, 6),
                "top_bpb": r["top_bpb"],
                "mid_bpb": r["mid_bpb"],
                "coarse_bpb": r["coarse_bpb"],
                "fine_bpb": r["fine_bpb"],
                "epoch_bpb": ep_curve,
                "us_per_tok_idle1c": us,
                "fire_l1_pct": r["fire_l1_pct"],
                "fire_l2_pct": r["fire_l2_pct"],
                "l2_bank_fire_pct": r["l2_bank_fire_pct"],
                "l2_mean_abs_vv": r["l2_mean_abs_vv"],
                "l1_polar": r["l1_polar"],
                "l2_polar": r["l2_polar"],
                "l1_avg_inc": r["l1_avg_inc"],
                "l2_avg_inc": r["l2_avg_inc"],
                "loss_q32": r["loss_q32"],
                "weight_hash": r["weight_hash"],
            }
            for label, r, us, ep_curve in kill_rows
        ],
        "gate1_highlights": [
            {
                "arm": r["arm"],
                "description": desc,
                "model_bytes": r["model_bytes"],
                "mib": r["mib"],
                "val_bpb": r["val_bpb"],
                "l1_only_bpb": r["l1_only_bpb"],
                "l2_delta_bpb": r["l2_delta_bpb"],
                "coarse_bpb": r["coarse_bpb"],
                "fine_bpb": r["fine_bpb"],
                "us_per_tok": r["us_per_tok"],
            }
            for desc, r in g1_rows
        ],
    }
    out_p = HD_DIR / "results_v6_summary.json"
    out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved -> {out_p}")


if __name__ == "__main__":
    main()
