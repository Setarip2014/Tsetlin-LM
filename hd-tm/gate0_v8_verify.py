#!/usr/bin/env python3
"""Gate 0 mandatory verification for HD-TM v8 (Routed L2 + W=512 POPCNT Retrieval)."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

from run_v8 import run_v8

HD_DIR = Path(__file__).resolve().parent
LUTS_H = HD_DIR / "hd_luts.h"
SRC_V8 = HD_DIR / "hd_tm_v8.c"
BIN_V8 = HD_DIR / "hd_tm_v8"
BUDGET_BYTES = 5372964  # Exact 5.1241 MiB parity with v6_kill_1L_add / v7_crisp

FP_PATTERN = re.compile(r"\b(float|double|exp|log|tanh|sqrt)\b", re.IGNORECASE)
FP_ASM_PATTERN = re.compile(
    r"\b(addss|addsd|subss|subsd|mulss|mulsd|divss|divsd|sqrtss|sqrtsd|"
    r"cvtsi2ss|cvtsi2sd|cvtss2sd|cvtsd2ss|cvtss2si|cvtsd2si|cvttss2si|cvttsd2si|"
    r"ucomiss|ucomisd|comiss|comisd|fmadd|fmsub|fnmadd|fnmsub|"
    r"vaddss|vaddsd|vsubss|vsubsd|vmulss|vmulsd|vdivss|vdivsd|"
    r"vaddps|vaddpd|vsubps|vsubpd|vmulps|vmulpd|vdivps|vdivpd|fld|fstp|fadd|fmul)\b"
)


def check_fp0(src: Path, binary: Path) -> dict:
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


def main() -> None:
    report: dict = {}

    # 1. FP=0 source grep + binary objdump
    report["fp0"] = check_fp0(SRC_V8, BIN_V8)
    print("PASS [FP=0]: 0 grep matches & 0 FP asm instructions in hd_tm_v8")

    # 2. Untrained CE sanity + strict <= 5,372,964 B parity across all splits
    split_specs = {
        "97_3_popcnt": [
            "--buckets", "16", "--dual-key", "1", "--top-i8", "1",
            "--shared-trunk", "0", "--l2-buckets", "1", "--l2-clauses", "1024",
            "--l2-top-i8", "0", "--l2-route", "lag0",
            "--popcnt-ret", "1", "--ret-vote", "1", "--induct", "1",
        ],
        "73_27_B16x512_d03": [
            "--buckets", "12", "--dual-key", "1", "--top-i8", "1",
            "--shared-trunk", "1", "--trunk-top-i8", "0", "--trunk-additive", "1",
            "--l2-buckets", "16", "--l2-clauses", "512", "--l2-top-i8", "1",
            "--l2-route", "d03", "--popcnt-ret", "1", "--ret-vote", "1", "--induct", "1",
        ],
        "73_27_B8x1024_d03": [
            "--buckets", "12", "--dual-key", "1", "--top-i8", "1",
            "--shared-trunk", "1", "--trunk-top-i8", "0", "--trunk-additive", "1",
            "--l2-buckets", "8", "--l2-clauses", "1024", "--l2-top-i8", "1",
            "--l2-route", "d03", "--popcnt-ret", "1", "--ret-vote", "1", "--induct", "1",
        ],
        "50_50_B16x1024_d03": [
            "--buckets", "8", "--dual-key", "1", "--top-i8", "1",
            "--shared-trunk", "1", "--trunk-top-i8", "0", "--trunk-additive", "1",
            "--l2-buckets", "16", "--l2-clauses", "1024", "--l2-top-i8", "1",
            "--l2-route", "d03", "--popcnt-ret", "1", "--ret-vote", "1", "--induct", "1",
        ],
        "50_50_notrunk_vpred": [
            "--buckets", "8", "--dual-key", "1", "--top-i8", "1",
            "--shared-trunk", "0", "--l2-buckets", "16", "--l2-clauses", "1024",
            "--l2-top-i8", "1", "--l2-route", "vpred",
            "--popcnt-ret", "1", "--ret-vote", "1", "--induct", "1",
        ],
    }

    report["untrained_ce"] = {}
    for name, flags in split_specs.items():
        r, _ = run_v8(["--arm", f"g0_v8_{name}_u"] + flags + ["--eval-untrained"], pin_core=0)
        assert r["model_bytes"] <= BUDGET_BYTES, f"{name} over budget: {r['model_bytes']} > {BUDGET_BYTES}"
        assert 2.879 <= r["val_bpb"] <= 3.50, f"{name} untrained CE out of bounds: {r['val_bpb']}"
        report["untrained_ce"][name] = {
            "model_bytes": r["model_bytes"],
            "l1_bytes": r["l1_bytes"],
            "l2_bytes": r["l2_bytes"],
            "ind_bytes": r["ind_bytes"],
            "ret_bytes": r["ret_bytes"],
            "mib": r["mib"],
            "val_bpb": r["val_bpb"],
        }
        print(
            f"PASS [Untrained CE & Parity {name}]: {r['model_bytes']:,} B ({r['mib']:.4f} MiB <= 5.1241) | "
            f"L1={r['l1_bytes']:,} L2={r['l2_bytes']:,} Ind={r['ind_bytes']} Ret={r['ret_bytes']} | BPB={r['val_bpb']:.4f}"
        )

    # 3. Bit-exact determinism + 1+1 checkpoint save/resume with Routed L2 (d03) + W=512 POPCNT
    det_common = [
        "--buckets", "12", "--dual-key", "1", "--top-i8", "1",
        "--shared-trunk", "1", "--trunk-top-i8", "0", "--trunk-additive", "1",
        "--l2-buckets", "16", "--l2-clauses", "512", "--l2-top-i8", "1",
        "--l2-route", "d03", "--l2-iface", "1", "--l2-tol", "0", "--l1-loss-mode", "0",
        "--l2-vmul-top", "4", "--l2-vmul", "10", "--l2-vmul-fine", "12",
        "--l2-vreg", "12", "--l2-vreg-fine", "6", "--l2-max-vv", "32",
        "--l2-w-shift-delta", "0", "--l2-ta-shift-delta", "0",
        "--popcnt-ret", "1", "--ret-vote", "1", "--induct", "1",
        "--train-tokens", "50000", "--seed", "42",
    ]
    r1, err1 = run_v8(["--arm", "g0_v8_det1", "--epochs", "2"] + det_common, pin_core=0)
    ckpt = str(HD_DIR / "ckpt_g0_v8_ep1.bin")
    run_v8(["--arm", "g0_v8_ep1", "--epochs", "1", "--save-ckpt", ckpt] + det_common, pin_core=0)
    r2, _ = run_v8(["--arm", "g0_v8_ep2", "--epochs", "2", "--load-ckpt", ckpt] + det_common, pin_core=0)
    Path(ckpt).unlink(missing_ok=True)
    assert r1["loss_q32"] == r2["loss_q32"], f"LOSS mismatch: {r1['loss_q32']} != {r2['loss_q32']}"
    assert r1["l1_only_loss_q32"] == r2["l1_only_loss_q32"], "L1_ONLY mismatch"
    assert r1["l1_ret_loss_q32"] == r2["l1_ret_loss_q32"], "L1_RET mismatch"
    assert r1["weight_hash"] == r2["weight_hash"], f"HASH mismatch: {r1['weight_hash']} != {r2['weight_hash']}"
    report["determinism"] = {
        "loss_q32": r1["loss_q32"],
        "l1_only_loss_q32": r1["l1_only_loss_q32"],
        "l1_ret_loss_q32": r1["l1_ret_loss_q32"],
        "val_bpb": r1["val_bpb"],
        "l1_only_bpb": r1["l1_only_bpb"],
        "ret_delta_bpb": r1["ret_delta_bpb"],
        "l2_delta_bpb": r1["l2_delta_bpb"],
        "ret_top1_prec_pct": r1["ret_top1_prec_pct"],
        "ret_topk_prec_pct": r1["ret_topk_prec_pct"],
        "ret_avg_age": r1["ret_avg_age"],
        "l2_bkt_min_pct": r1["l2_bkt_min_pct"],
        "l2_bkt_max_pct": r1["l2_bkt_max_pct"],
        "weight_hash": r1["weight_hash"],
        "ckpt_resume_bit_exact": True,
    }
    print(
        f"PASS [Determinism + 1+1 Ckpt]: LOSS_Q32={r1['loss_q32']} BPB={r1['val_bpb']:.4f} "
        f"(L1={r1['l1_only_bpb']:.4f} RET_d={r1['ret_delta_bpb']:+.4f} L2_d={r1['l2_delta_bpb']:+.4f}) "
        f"| bkt={r1['l2_bkt_min_pct']:.1f}..{r1['l2_bkt_max_pct']:.1f}% | HASH={r1['weight_hash']}"
    )
    if err1.strip():
        print(err1.strip())

    # 4. Idle 1-core synthetic decode speed (k=10): POPCNT OFF vs ON across splits
    bench_specs = {
        "97_3_noret": [
            "--buckets", "16", "--dual-key", "1", "--top-i8", "1",
            "--shared-trunk", "0", "--l2-buckets", "1", "--l2-clauses", "1024",
            "--l2-top-i8", "1", "--l2-route", "lag0", "--popcnt-ret", "0", "--induct", "1",
        ],
        "97_3_popcnt": split_specs["97_3_popcnt"],
        "73_27_B16x512_d03": split_specs["73_27_B16x512_d03"],
        "50_50_notrunk_vpred": split_specs["50_50_notrunk_vpred"],
        "50_50_B16x1024_d03": split_specs["50_50_B16x1024_d03"],
    }
    report["decode_1c_k10"] = {}
    for name, flags in bench_specs.items():
        b, _ = run_v8(["--arm", f"g0_v8_b_{name}"] + flags + ["--eval-untrained", "--bench-decode-k", "10"], pin_core=0)
        report["decode_1c_k10"][name] = {
            "us_per_tok": b["us_per_tok"],
            "fire_l1_pct": b["fire_l1_pct"],
            "fire_l2_pct": b["fire_l2_pct"],
            "ret_match_cnt": b["ret_match_cnt"],
        }
        print(
            f"PASS [1c Decode k=10 {name}]: {b['us_per_tok']:.2f} us/tok "
            f"(F1={b['fire_l1_pct']:.2f}% F2={b['fire_l2_pct']:.2f}%)"
        )

    out_path = HD_DIR / "results_v8_gate0.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved Gate 0 report -> {out_path}")


if __name__ == "__main__":
    main()
