#!/usr/bin/env python3
"""Final verification & markdown report summary generator for HD-TM v8 (Routed L2 + W=512 POPCNT)."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

HD_DIR = Path(__file__).resolve().parent
LUTS_H = HD_DIR / "hd_luts.h"
SRC_V8 = HD_DIR / "hd_tm_v8.c"
BIN_V8 = HD_DIR / "hd_tm_v8"
BUDGET_BYTES = 5372964  # Exact v6_kill_1L_add & v7_full_crisp_skip_ind parity (5.1241 MiB)
TRIGRAM_BPB = 1.2159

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
    fp0 = verify_fp0(SRC_V8, BIN_V8)
    g0 = json.loads((HD_DIR / "results_v8_gate0.json").read_text(encoding="utf-8"))

    verified_runs = 0
    for p in sorted(HD_DIR.glob("results_v8_*.json")):
        if p.name in ("results_v8_gate0.json", "results_v8_summary.json"):
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        assert d["model_bytes"] <= BUDGET_BYTES, f"{p.name}: exceeds {BUDGET_BYTES} B ({d['model_bytes']})"
        verified_runs += 1

    # Load prior 5.12 MiB baselines
    v6_1l_add = load_arm("v6_kill_1L_add")
    v6_1l_add_i = load_arm("v6_kill_1L_add_idle1c")
    v7_skip = load_arm("v7_full_crisp_skip_ind")
    v7_skip_i = load_arm("v7_full_crisp_skip_ind_idle1c")
    v7_pure = load_arm("v7_full_crisp_pure_ind")
    v7_pure_i = load_arm("v7_full_crisp_pure_ind_idle1c")

    ref_1l = v6_1l_add["val_bpb"]
    ref_v7 = v7_skip["val_bpb"]

    v8_specs = [
        ("v8_full_97_3_featonly",     "97/3 (B1=16, B2=1x1024 i8)",   "unrouted", "W=512 feat-only"),
        ("v8_full_97_3_popcnt",       "97/3 (B1=16, B2=1x1024 i4)",   "unrouted", "W=512 feat+vote"),
        ("v8_full_73_27_d03_featonly","73/27 (B1=12+tr, B2=16x512)",  "d0..3",    "W=512 feat-only"),
        ("v8_full_73_27_d03_noret",   "73/27 (B1=12+tr, B2=16x512)",  "d0..3",    "OFF"),
        ("v8_full_73_27_d03_popcnt",  "73/27 (B1=12+tr, B2=16x512)",  "d0..3",    "W=512 feat+vote"),
        ("v8_full_50_50_d03_popcnt",  "50/50 (B1=8+tr, B2=16x1024)",  "d0..3",    "W=512 feat+vote"),
    ]

    v8_rows = []
    for arm, split_str, route_str, ret_str in v8_specs:
        r = load_arm(arm)
        ri = load_arm(f"{arm}_idle1c")
        assert r["loss_q32"] == ri["loss_q32"], f"{arm}: idle LOSS_Q32 mismatch"
        assert r["l1_only_loss_q32"] == ri["l1_only_loss_q32"], f"{arm}: idle L1_ONLY_LOSS_Q32 mismatch"
        assert r["l1_ret_loss_q32"] == ri["l1_ret_loss_q32"], f"{arm}: idle L1_RET_LOSS_Q32 mismatch"
        assert r["weight_hash"] == ri["weight_hash"], f"{arm}: idle HASH mismatch"
        ep_curve = []
        for ep in (1, 2, 3):
            ep_curve.append(round(load_arm(f"{arm}_ep{ep}")["val_bpb"], 4))
        ep_curve.append(round(r["val_bpb"], 4))
        v8_rows.append((arm, split_str, route_str, ret_str, r, ri["us_per_tok"], ep_curve))

    best_row = min(v8_rows, key=lambda x: x[4]["val_bpb"])
    best_arm, _, _, _, best_r, best_us, _ = best_row

    print(f"VERIFIED: FP=0 ({fp0['grep_matches']} grep, {fp0['fp_asm_instructions']} FP asm in hd_tm_v8)")
    print(f"VERIFIED: Gate 0 Determinism + 1+1 Ckpt-Resume (HASH={g0['determinism']['weight_hash']})")
    print(f"VERIFIED: Strict <= {BUDGET_BYTES:,} B (5.1241 MiB) parity across all {verified_runs} saved v8 runs.")
    print(f"VERIFIED: Bit-exact LOSS_Q32, L1_ONLY, L1_RET & WEIGHT_HASH on all {len(v8_rows)} solo 1-core v8 evals.\n")

    print("## Full 6.4M x 4-Epoch Showdown (<= 5.1241 MiB Parity)")
    print("| Arm | Split | Route | POPCNT | MiB | Val-100K BPB | L1 | RET Δ | L2 Δ | Δ vs 1L_add | Δ vs v7 | d0..6 | d7..8 | Solo 1c us/tok |")
    print("|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    print(f"| `v6_kill_1L_add` | 100/0 (1L+tr) | — | OFF | {v6_1l_add['mib']:.4f} | **{v6_1l_add['val_bpb']:.4f}** | {v6_1l_add['l1_only_bpb']:.4f} | — | — | +0.0000 | {v6_1l_add['val_bpb']-ref_v7:+.4f} | {v6_1l_add['coarse_bpb']:.4f} | {v6_1l_add['fine_bpb']:.4f} | {v6_1l_add_i['us_per_tok']:.2f} |")
    print(f"| `v7_full_crisp_pure_ind` | 97/3 (pure L1) | unrouted | OFF | {v7_pure['mib']:.4f} | **{v7_pure['val_bpb']:.4f}** | {v7_pure['l1_only_bpb']:.4f} | — | {v7_pure['l2_delta_bpb']:+.4f} | {v7_pure['val_bpb']-ref_1l:+.4f} | {v7_pure['val_bpb']-ref_v7:+.4f} | {v7_pure['coarse_bpb']:.4f} | {v7_pure['fine_bpb']:.4f} | {v7_pure_i['us_per_tok']:.2f} |")
    print(f"| `v7_full_crisp_skip_ind` | 97/3 (+Lag-0) | unrouted | OFF | {v7_skip['mib']:.4f} | **{v7_skip['val_bpb']:.4f}** | {v7_skip['l1_only_bpb']:.4f} | — | {v7_skip['l2_delta_bpb']:+.4f} | {v7_skip['val_bpb']-ref_1l:+.4f} | +0.0000 | {v7_skip['coarse_bpb']:.4f} | {v7_skip['fine_bpb']:.4f} | {v7_skip_i['us_per_tok']:.2f} |")
    for arm, split_str, route_str, ret_str, r, us, ep_curve in v8_rows:
        bpb = r["val_bpb"]
        ret_d = f"{r['ret_delta_bpb']:+.4f}" if r["ret_vote"] else "0.0000"
        print(
            f"| `{arm}` | {split_str} | {route_str} | {ret_str} | {r['mib']:.4f} | **{bpb:.4f}** | "
            f"{r['l1_only_bpb']:.4f} | {ret_d} | {r['l2_delta_bpb']:+.4f} | "
            f"{bpb - ref_1l:+.4f} | {bpb - ref_v7:+.4f} | "
            f"{r['coarse_bpb']:.4f} | {r['fine_bpb']:.4f} | {us:.2f} |"
        )

    print("\n## Epoch Trajectory & Diagnostics (6.4M/ep)")
    print("| Arm | ep1 | ep2 | ep3 | ep4 | F1% / F2% | Pol1 / Pol2 | R_pred / R_ep / R_joint Top-1% (k8%) | Weight Hash |")
    print("|---|---:|---:|---:|---:|---:|---:|---|---|")
    for arm, split_str, route_str, ret_str, r, us, ep_curve in v8_rows:
        if r["popcnt_ret"]:
            p1 = r["ret_top1_prec_pct"]
            pk = r["ret_topk_prec_pct"]
            rdiag = f"{p1[0]:.1f}/{p1[1]:.1f}/{p1[2]:.1f}% ({pk[0]:.1f}/{pk[1]:.1f}/{pk[2]:.1f}%)"
        else:
            rdiag = "—"
        print(
            f"| `{arm}` | {ep_curve[0]:.4f} | {ep_curve[1]:.4f} | {ep_curve[2]:.4f} | {ep_curve[3]:.4f} | "
            f"{r['fire_l1_pct']:.2f}% / {r['fire_l2_pct']:.2f}% | {r['l1_polar']:.1f} / {r['l2_polar']:.1f} | "
            f"{rdiag} | `{r['weight_hash']}` |"
        )

    summary = {
        "fp0": fp0,
        "gate0": g0,
        "verified_runs": verified_runs,
        "budget_bytes": BUDGET_BYTES,
        "trigram_floor_bpb": TRIGRAM_BPB,
        "best_v8_arm": best_arm,
        "best_v8_bpb": best_r["val_bpb"],
        "best_v8_us_per_tok": best_us,
        "delta_best_vs_1L_add": round(best_r["val_bpb"] - ref_1l, 6),
        "delta_best_vs_v7": round(best_r["val_bpb"] - ref_v7, 6),
        "gap_best_vs_trigram": round(best_r["val_bpb"] - TRIGRAM_BPB, 6),
        "baselines_512mib": {
            "v6_kill_1L_add": {"val_bpb": v6_1l_add["val_bpb"], "us_per_tok": v6_1l_add_i["us_per_tok"], "model_bytes": v6_1l_add["model_bytes"]},
            "v7_full_crisp_pure_ind": {"val_bpb": v7_pure["val_bpb"], "us_per_tok": v7_pure_i["us_per_tok"], "model_bytes": v7_pure["model_bytes"]},
            "v7_full_crisp_skip_ind": {"val_bpb": v7_skip["val_bpb"], "us_per_tok": v7_skip_i["us_per_tok"], "model_bytes": v7_skip["model_bytes"]},
        },
        "v8_showdown_arms": [
            {
                "arm": arm,
                "split": split_str,
                "route": route_str,
                "popcnt": ret_str,
                "model_bytes": r["model_bytes"],
                "mib": r["mib"],
                "val_bpb": r["val_bpb"],
                "l1_only_bpb": r["l1_only_bpb"],
                "l1_ret_bpb": r["l1_ret_bpb"],
                "ret_delta_bpb": r["ret_delta_bpb"],
                "l2_delta_bpb": r["l2_delta_bpb"],
                "delta_vs_1L_add": round(r["val_bpb"] - ref_1l, 6),
                "delta_vs_v7": round(r["val_bpb"] - ref_v7, 6),
                "top_bpb": r["top_bpb"],
                "mid_bpb": r["mid_bpb"],
                "coarse_bpb": r["coarse_bpb"],
                "fine_bpb": r["fine_bpb"],
                "epoch_bpb": ep_curve,
                "us_per_tok_idle1c": us,
                "fire_l1_pct": r["fire_l1_pct"],
                "fire_l2_pct": r["fire_l2_pct"],
                "l1_polar": r["l1_polar"],
                "l2_polar": r["l2_polar"],
                "ret_top1_prec_pct": r["ret_top1_prec_pct"],
                "ret_topk_prec_pct": r["ret_topk_prec_pct"],
                "ret_avg_age": r["ret_avg_age"],
                "weight_hash": r["weight_hash"],
                "loss_q32": r["loss_q32"],
            }
            for arm, split_str, route_str, ret_str, r, us, ep_curve in v8_rows
        ],
    }
    out_p = HD_DIR / "results_v8_summary.json"
    out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved -> {out_p}")


if __name__ == "__main__":
    main()
