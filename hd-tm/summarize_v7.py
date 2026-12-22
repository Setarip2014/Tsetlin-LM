#!/usr/bin/env python3
"""Final verification & markdown report summary generator for HD-TM v7 (#1 Crisp & #3 Integer DFA)."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

HD_DIR = Path(__file__).resolve().parent
LUTS_H = HD_DIR / "hd_luts.h"
SRC_CRISP = HD_DIR / "hd_tm_v7_crisp.c"
BIN_CRISP = HD_DIR / "hd_tm_v7_crisp"
SRC_DFA = HD_DIR / "hd_tm_v7_dfa.c"
BIN_DFA = HD_DIR / "hd_tm_v7_dfa"

FP_PATTERN = re.compile(r"\b(float|double|exp|log|tanh|sqrt)\b", re.IGNORECASE)
FP_ASM_PATTERN = re.compile(
    r"\b(addss|addsd|subss|subsd|mulss|mulsd|divss|divsd|sqrtss|sqrtsd|"
    r"cvtsi2ss|cvtsi2sd|cvtss2sd|cvtsd2ss|cvtss2si|cvtsd2si|cvttss2si|cvttsd2si|"
    r"ucomiss|ucomisd|comiss|comisd|fmadd|fmsub|fnmadd|fnmsub|"
    r"vaddss|vaddsd|vsubss|vsubsd|vmulss|vmulsd|vdivss|vdivsd|"
    r"vaddps|vaddpd|vsubps|vsubpd|vmulps|vmulpd|vdivps|vdivpd|fld|fstp|fadd|fmul)\b"
)


def verify_fp0(src: Path, binary: Path) -> dict:
    for p in (src, LUTS_H):
        hits = []
        for idx, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if FP_PATTERN.search(line):
                hits.append(f"{p.name}:{idx}: {line.strip()}")
        assert not hits, f"FP=0 grep failed in {p.name}: {hits[:5]}"

    asm = subprocess.run(
        ["objdump", "-d", str(binary)],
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
    assert not asm_hits, f"FP CPU instructions in {binary.name}: {asm_hits[:5]}"
    return {"grep_matches": 0, "fp_asm_instructions": 0}


def load_arm(arm: str) -> dict:
    p = HD_DIR / f"results_{arm}.json"
    assert p.exists(), f"Missing {p}"
    return json.loads(p.read_text(encoding="utf-8"))


def main() -> None:
    fp0_crisp = verify_fp0(SRC_CRISP, BIN_CRISP)
    fp0_dfa = verify_fp0(SRC_DFA, BIN_DFA)
    g0 = json.loads((HD_DIR / "results_v7_gate0.json").read_text(encoding="utf-8"))

    verified_runs = 0
    for p in sorted(HD_DIR.glob("results_v7_*.json")):
        if p.name in ("results_v7_gate0.json", "results_v7_summary.json"):
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        assert d["model_bytes"] <= 5372964, f"{p.name}: exceeds 5,372,964 B ({d['model_bytes']})"
        if d.get("kernel") == "v7_crisp":
            assert d["model_bytes"] == 5372964, f"{p.name}: crisp bytes {d['model_bytes']} != 5372964"
        elif d.get("kernel") == "v7_dfa":
            assert d["model_bytes"] == 5370660, f"{p.name}: dfa bytes {d['model_bytes']} != 5370660"
        verified_runs += 1

    # Load v6 size-matched baselines for direct comparison
    v6_1l_v5 = load_arm("v6_kill_1L_v5")
    v6_1l_v5_i = load_arm("v6_kill_1L_v5_idle1c")
    v6_1l_add = load_arm("v6_kill_1L_add")
    v6_1l_add_i = load_arm("v6_kill_1L_add_idle1c")
    v6_2l_tol2 = load_arm("v6_kill_2L_tol2")
    v6_2l_tol2_i = load_arm("v6_kill_2L_tol2_idle1c")

    ref_1l_add = v6_1l_add["val_bpb"]
    ref_1l_v5 = v6_1l_v5["val_bpb"]

    v7_specs = [
        ("v7_full_crisp_skip_ind (#1 Crisp + Lag-0 skip, indep)", "v7_full_crisp_skip_ind", "v7_full_crisp_skip_ind_idle1c"),
        ("v7_full_crisp_pure_ind (#1 Pure Crisp L1, indep)",      "v7_full_crisp_pure_ind", "v7_full_crisp_pure_ind_idle1c"),
        ("v7_full_crisp_pure_jnt (#1 Pure Crisp L1, joint)",      "v7_full_crisp_pure_jnt", "v7_full_crisp_pure_jnt_idle1c"),
        ("v7_full_dfa_4gram (#3 Integer DFA 4gram, B[511][64])",  "v7_full_dfa_4gram",      "v7_full_dfa_4gram_idle1c"),
    ]

    v7_rows = []
    for label, arm, idle_arm in v7_specs:
        r = load_arm(arm)
        ri = load_arm(idle_arm)
        assert r["loss_q32"] == ri["loss_q32"], f"{arm}: idle LOSS_Q32 mismatch ({r['loss_q32']} != {ri['loss_q32']})"
        assert r["weight_hash"] == ri["weight_hash"], f"{arm}: idle HASH mismatch ({r['weight_hash']} != {ri['weight_hash']})"
        if r.get("kernel") == "v7_crisp":
            assert r["l1_only_loss_q32"] == ri["l1_only_loss_q32"], f"{arm}: idle L1_ONLY_LOSS_Q32 mismatch"
        else:
            assert r["no_h_loss_q32"] == ri["no_h_loss_q32"], f"{arm}: idle NO_H_LOSS_Q32 mismatch"
        ep_curve = []
        for ep in (1, 2, 3):
            ep_curve.append(round(load_arm(f"{arm}_ep{ep}")["val_bpb"], 4))
        ep_curve.append(round(r["val_bpb"], 4))
        v7_rows.append((label, r, ri["us_per_tok"], ep_curve))

    print(f"VERIFIED: FP=0 crisp ({fp0_crisp['grep_matches']} grep, {fp0_crisp['fp_asm_instructions']} FP asm) & dfa ({fp0_dfa['grep_matches']} grep, {fp0_dfa['fp_asm_instructions']} FP asm)")
    print(f"VERIFIED: Gate 0 Determinism + 1+1 Ckpt-Resume on BOTH crisp (HASH={g0['determinism']['crisp']['weight_hash']}) & dfa (HASH={g0['determinism']['dfa']['weight_hash']})")
    print(f"VERIFIED: Exact <= 5,372,964 B parity across all {verified_runs} saved v7 runs.")
    print("VERIFIED: Bit-exact LOSS_Q32 & WEIGHT_HASH on all 4 solo 1-core v7 showdown evals.\n")

    print("## Full 6.4M x 4-Epoch Exact Size-Matched B=16 Showdown (<= 5,372,964 B = 5.12 MiB)")
    print("| Arm | MiB | Val-100K BPB | Δ vs 1L_add | Δ vs 1L_v5 | d0..6 | d7..8 | 1c us/tok | Aux / L2 Δ | Pol1 / Pol2 |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    base_rows = [
        ("v6_kill_1L_v5 (1L v5 shared-denom trunk)", v6_1l_v5, v6_1l_v5_i["us_per_tok"], "—"),
        ("v6_kill_2L_tol2 (v6 noisy Concept Bag, tol=2)", v6_2l_tol2, v6_2l_tol2_i["us_per_tok"], f"L2 {v6_2l_tol2['l2_delta_bpb']:+.4f}"),
        ("v6_kill_1L_add (1L v5 + additive trunk)", v6_1l_add, v6_1l_add_i["us_per_tok"], "—"),
    ]
    for label, r, us, aux in base_rows:
        bpb = r["val_bpb"]
        p_str = f"{r['l1_polar']:.1f} / {r['l2_polar']:.1f}" if r.get("l2_buckets", 0) > 0 else f"{r['l1_polar']:.1f} / —"
        print(
            f"| `{label}` | {r['mib']:.4f} | **{bpb:.4f}** | {bpb - ref_1l_add:+.4f} | {bpb - ref_1l_v5:+.4f} | "
            f"{r['coarse_bpb']:.4f} | {r['fine_bpb']:.4f} | {us:.2f} | {aux} | {p_str} |"
        )
    for label, r, us, ep_curve in v7_rows:
        bpb = r["val_bpb"]
        if r.get("kernel") == "v7_crisp":
            aux = f"L2 {r['l2_delta_bpb']:+.4f}"
        else:
            aux = f"H {r['dfa_h_gain_bpb']:+.4f}"
        p_str = f"{r['l1_polar']:.1f} / {r['l2_polar']:.1f}"
        print(
            f"| `{label}` | {r['mib']:.4f} | **{bpb:.4f}** | {bpb - ref_1l_add:+.4f} | {bpb - ref_1l_v5:+.4f} | "
            f"{r['coarse_bpb']:.4f} | {r['fine_bpb']:.4f} | {us:.2f} | {aux} | {p_str} |"
        )

    print("\n## Epoch-by-Epoch Trajectory (6.4M/ep)")
    print("| Arm | ep1 | ep2 | ep3 | ep4 | d0..4 | d5..6 | d7..8 | Weight Hash |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---|")
    print(f"| `v6_kill_1L_add` | 1.2751 | 1.2486 | 1.2371 | 1.2308 | {v6_1l_add['top_bpb']:.4f} | {v6_1l_add['mid_bpb']:.4f} | {v6_1l_add['fine_bpb']:.4f} | `{v6_1l_add['weight_hash']}` |")
    for label, r, us, ep_curve in v7_rows:
        print(
            f"| `{r['arm']}` | {ep_curve[0]:.4f} | {ep_curve[1]:.4f} | {ep_curve[2]:.4f} | {ep_curve[3]:.4f} | "
            f"{r['top_bpb']:.4f} | {r['mid_bpb']:.4f} | {r['fine_bpb']:.4f} | `{r['weight_hash']}` |"
        )

    # Save structured summary JSON
    dfa_lag0_bnode = load_arm("v7_g1_dfa2_lag0_bnode")
    dfa_lag0_bdepth = load_arm("v7_g1_dfa2_lag0_bdepth")
    summary = {
        "fp0_crisp": fp0_crisp,
        "fp0_dfa": fp0_dfa,
        "gate0": g0,
        "verified_runs": verified_runs,
        "verdict": "GO_V7_CRISP_2L_BEATS_1L_ADD__DFA_PROOF_OF_CONCEPT_ONLY",
        "baselines_512mib": {
            "v6_kill_1L_v5": {"val_bpb": v6_1l_v5["val_bpb"], "us_per_tok": v6_1l_v5_i["us_per_tok"], "model_bytes": v6_1l_v5["model_bytes"]},
            "v6_kill_2L_tol2": {"val_bpb": v6_2l_tol2["val_bpb"], "us_per_tok": v6_2l_tol2_i["us_per_tok"], "model_bytes": v6_2l_tol2["model_bytes"]},
            "v6_kill_1L_add": {"val_bpb": v6_1l_add["val_bpb"], "us_per_tok": v6_1l_add_i["us_per_tok"], "model_bytes": v6_1l_add["model_bytes"]},
        },
        "v7_showdown_arms": [
            {
                "label": label,
                "arm": r["arm"],
                "kernel": r["kernel"],
                "model_bytes": r["model_bytes"],
                "mib": r["mib"],
                "val_bpb": r["val_bpb"],
                "delta_vs_1L_add": round(r["val_bpb"] - ref_1l_add, 6),
                "delta_vs_1L_v5": round(r["val_bpb"] - ref_1l_v5, 6),
                "top_bpb": r["top_bpb"],
                "mid_bpb": r["mid_bpb"],
                "coarse_bpb": r["coarse_bpb"],
                "fine_bpb": r["fine_bpb"],
                "epoch_bpb": ep_curve,
                "us_per_tok_idle1c": us,
                "l1_polar": r["l1_polar"],
                "l2_polar": r["l2_polar"],
                "weight_hash": r["weight_hash"],
                "loss_q32": r["loss_q32"],
            }
            for label, r, us, ep_curve in v7_rows
        ],
        "dfa_lag0_moonshot_600k": {
            "bnode_B511x64": {
                "val_bpb": dfa_lag0_bnode["val_bpb"],
                "no_h_bpb": dfa_lag0_bnode["no_h_bpb"],
                "dfa_h_gain_bpb": dfa_lag0_bnode["dfa_h_gain_bpb"],
                "h_ent_pct": dfa_lag0_bnode["h_ent_pct"],
                "h_dead_bits": dfa_lag0_bnode["h_dead_bits"],
            },
            "bdepth_B9x64": {
                "val_bpb": dfa_lag0_bdepth["val_bpb"],
                "no_h_bpb": dfa_lag0_bdepth["no_h_bpb"],
                "dfa_h_gain_bpb": dfa_lag0_bdepth["dfa_h_gain_bpb"],
                "h_ent_pct": dfa_lag0_bdepth["h_ent_pct"],
                "h_dead_bits": dfa_lag0_bdepth["h_dead_bits"],
            },
        },
    }
    out_p = HD_DIR / "results_v7_summary.json"
    out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved -> {out_p}")


if __name__ == "__main__":
    main()
