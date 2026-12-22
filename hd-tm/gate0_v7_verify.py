#!/usr/bin/env python3
"""Gate 0 mandatory verification for HD-TM v7 Crisp (#1) and Integer DFA (#3)."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

from run_v7_crisp import run_v7_crisp
from run_v7_dfa import run_v7_dfa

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
    report = {}

    # 1. FP=0 on both binaries
    report["fp0_crisp"] = check_fp0(SRC_CRISP, BIN_CRISP)
    report["fp0_dfa"] = check_fp0(SRC_DFA, BIN_DFA)
    print("PASS [FP=0]: 0 grep matches & 0 FP asm instructions in BOTH hd_tm_v7_crisp and hd_tm_v7_dfa")

    # 2. Untrained CE sanity + exact footprint parity
    u_crisp, _ = run_v7_crisp([
        "--arm", "g0_v7_crisp_untrained",
        "--buckets", "16", "--dual-key", "1", "--top-i8", "1",
        "--l2-buckets", "1", "--l2-clauses", "1024", "--l2-top-i8", "1",
        "--l2-iface", "1", "--induct", "1", "--eval-untrained",
    ], pin_core=0)
    assert u_crisp["model_bytes"] == 5372964, f"Expected 5372964 B, got {u_crisp['model_bytes']}"
    assert 2.879 <= u_crisp["val_bpb"] <= 3.50, f"Untrained CE out of bounds: {u_crisp['val_bpb']}"

    u_dfa_lag0, _ = run_v7_dfa([
        "--arm", "g0_v7_dfa_lag0_untrained",
        "--buckets", "16", "--dual-key", "1", "--top-i8", "1",
        "--dfa-h", "64", "--dfa-b1", "4", "--dfa-skip-mode", "lag0",
        "--induct", "1", "--eval-untrained",
    ], pin_core=0)
    assert u_dfa_lag0["model_bytes"] == 5370660, f"Expected 5370660 B, got {u_dfa_lag0['model_bytes']}"
    assert u_dfa_lag0["model_bytes"] <= 5372964
    assert 2.879 <= u_dfa_lag0["val_bpb"] <= 3.50, f"Untrained CE out of bounds: {u_dfa_lag0['val_bpb']}"

    u_dfa_4g, _ = run_v7_dfa([
        "--arm", "g0_v7_dfa_4g_untrained",
        "--buckets", "16", "--dual-key", "1", "--top-i8", "1",
        "--dfa-h", "64", "--dfa-b1", "4", "--dfa-skip-mode", "4gram",
        "--induct", "1", "--eval-untrained",
    ], pin_core=0)
    assert u_dfa_4g["model_bytes"] == 5370660
    assert 2.879 <= u_dfa_4g["val_bpb"] <= 3.50

    report["untrained_ce"] = {
        "v7_crisp": {"model_bytes": u_crisp["model_bytes"], "mib": u_crisp["mib"], "val_bpb": u_crisp["val_bpb"]},
        "v7_dfa_lag0": {"model_bytes": u_dfa_lag0["model_bytes"], "mib": u_dfa_lag0["mib"], "val_bpb": u_dfa_lag0["val_bpb"]},
        "v7_dfa_4gram": {"model_bytes": u_dfa_4g["model_bytes"], "mib": u_dfa_4g["mib"], "val_bpb": u_dfa_4g["val_bpb"]},
    }
    print(
        f"PASS [Untrained CE & Parity]: crisp={u_crisp['model_bytes']}B ({u_crisp['mib']:.4f} MiB, BPB={u_crisp['val_bpb']:.4f}) | "
        f"dfa={u_dfa_4g['model_bytes']}B ({u_dfa_4g['mib']:.4f} MiB <= 5.1241, BPB={u_dfa_4g['val_bpb']:.4f})"
    )

    # 3. Bit-exact determinism + 1+1 checkpoint save/resume for BOTH kernels
    crisp_common = [
        "--buckets", "16", "--dual-key", "1", "--top-i8", "1",
        "--l2-buckets", "1", "--l2-clauses", "1024", "--l2-top-i8", "1",
        "--l2-iface", "1", "--l2-tol", "0", "--l1-loss-mode", "1",
        "--l2-vmul-top", "2", "--l2-vmul", "6", "--l2-vmul-fine", "8",
        "--l2-vreg", "24", "--l2-vreg-fine", "12", "--l2-max-vv", "24",
        "--l2-w-shift-delta", "1", "--l2-ta-shift-delta", "1",
        "--induct", "1", "--train-tokens", "50000", "--seed", "42",
    ]
    c_run1, _ = run_v7_crisp(["--arm", "g0_crisp_det1", "--epochs", "2"] + crisp_common, pin_core=0)
    ckpt_c = str(HD_DIR / "ckpt_g0_v7_crisp_ep1.bin")
    run_v7_crisp(["--arm", "g0_crisp_ep1", "--epochs", "1", "--save-ckpt", ckpt_c] + crisp_common, pin_core=0)
    c_run2, _ = run_v7_crisp(["--arm", "g0_crisp_ep2", "--epochs", "2", "--load-ckpt", ckpt_c] + crisp_common, pin_core=0)
    Path(ckpt_c).unlink(missing_ok=True)
    assert c_run1["loss_q32"] == c_run2["loss_q32"], f"Crisp LOSS mismatch: {c_run1['loss_q32']} != {c_run2['loss_q32']}"
    assert c_run1["l1_only_loss_q32"] == c_run2["l1_only_loss_q32"], "Crisp L1 LOSS mismatch"
    assert c_run1["weight_hash"] == c_run2["weight_hash"], f"Crisp HASH mismatch: {c_run1['weight_hash']} != {c_run2['weight_hash']}"
    print(f"PASS [Crisp Determinism + 1+1 Ckpt]: LOSS_Q32={c_run1['loss_q32']} BPB={c_run1['val_bpb']:.4f} HASH={c_run1['weight_hash']}")

    dfa_common = [
        "--buckets", "16", "--dual-key", "1", "--top-i8", "1",
        "--dfa-h", "64", "--dfa-b1", "4", "--dfa-skip-mode", "4gram",
        "--dfa-b-mode", "1", "--dfa-homeo", "1",
        "--induct", "1", "--train-tokens", "50000", "--seed", "42",
    ]
    d_run1, _ = run_v7_dfa(["--arm", "g0_dfa_det1", "--epochs", "2"] + dfa_common, pin_core=0)
    ckpt_d = str(HD_DIR / "ckpt_g0_v7_dfa_ep1.bin")
    run_v7_dfa(["--arm", "g0_dfa_ep1", "--epochs", "1", "--save-ckpt", ckpt_d] + dfa_common, pin_core=0)
    d_run2, _ = run_v7_dfa(["--arm", "g0_dfa_ep2", "--epochs", "2", "--load-ckpt", ckpt_d] + dfa_common, pin_core=0)
    Path(ckpt_d).unlink(missing_ok=True)
    assert d_run1["loss_q32"] == d_run2["loss_q32"], f"DFA LOSS mismatch: {d_run1['loss_q32']} != {d_run2['loss_q32']}"
    assert d_run1["no_h_loss_q32"] == d_run2["no_h_loss_q32"], "DFA NO_H LOSS mismatch"
    assert d_run1["weight_hash"] == d_run2["weight_hash"], f"DFA HASH mismatch: {d_run1['weight_hash']} != {d_run2['weight_hash']}"
    print(f"PASS [DFA Determinism + 1+1 Ckpt]: LOSS_Q32={d_run1['loss_q32']} BPB={d_run1['val_bpb']:.4f} (H_ent={d_run1['h_ent_pct']:.1f}%, dead={d_run1['h_dead_bits']}/64) HASH={d_run1['weight_hash']}")

    # 4. Idle 1-core synthetic decode speed (k=10)
    b_crisp, _ = run_v7_crisp([
        "--arm", "g0_crisp_bench",
        "--buckets", "16", "--dual-key", "1", "--top-i8", "1",
        "--l2-buckets", "1", "--l2-clauses", "1024", "--l2-top-i8", "1",
        "--l2-iface", "1", "--l2-tol", "0", "--induct", "1",
        "--eval-untrained", "--bench-decode-k", "10",
    ], pin_core=0)
    b_dfa_lag0, _ = run_v7_dfa([
        "--arm", "g0_dfa_lag0_bench",
        "--buckets", "16", "--dual-key", "1", "--top-i8", "1",
        "--dfa-h", "64", "--dfa-b1", "4", "--dfa-skip-mode", "lag0",
        "--induct", "1", "--eval-untrained", "--bench-decode-k", "10",
    ], pin_core=0)
    b_dfa_4g, _ = run_v7_dfa([
        "--arm", "g0_dfa_4g_bench",
        "--buckets", "16", "--dual-key", "1", "--top-i8", "1",
        "--dfa-h", "64", "--dfa-b1", "4", "--dfa-skip-mode", "4gram",
        "--induct", "1", "--eval-untrained", "--bench-decode-k", "10",
    ], pin_core=0)

    report["determinism"] = {
        "crisp": {
            "loss_q32": c_run1["loss_q32"],
            "val_bpb": c_run1["val_bpb"],
            "weight_hash": c_run1["weight_hash"],
            "ckpt_resume_bit_exact": True,
        },
        "dfa": {
            "loss_q32": d_run1["loss_q32"],
            "no_h_loss_q32": d_run1["no_h_loss_q32"],
            "val_bpb": d_run1["val_bpb"],
            "h_ent_pct": d_run1["h_ent_pct"],
            "h_dead_bits": d_run1["h_dead_bits"],
            "weight_hash": d_run1["weight_hash"],
            "ckpt_resume_bit_exact": True,
        },
    }
    report["decode_1c_k10"] = {
        "v7_crisp": {"us_per_tok": b_crisp["us_per_tok"], "fire_l1_pct": b_crisp["fire_l1_pct"], "fire_l2_pct": b_crisp["fire_l2_pct"]},
        "v7_dfa_lag0": {"us_per_tok": b_dfa_lag0["us_per_tok"], "fire_l1_pct": b_dfa_lag0["fire_l1_pct"], "fire_l2_pct": b_dfa_lag0["fire_l2_pct"]},
        "v7_dfa_4gram": {"us_per_tok": b_dfa_4g["us_per_tok"], "fire_l1_pct": b_dfa_4g["fire_l1_pct"], "fire_l2_pct": b_dfa_4g["fire_l2_pct"]},
    }
    print(
        f"PASS [1c Decode k=10]: v7_crisp={b_crisp['us_per_tok']:.2f} us/tok | "
        f"v7_dfa_lag0={b_dfa_lag0['us_per_tok']:.2f} us/tok | v7_dfa_4gram={b_dfa_4g['us_per_tok']:.2f} us/tok"
    )

    out_p = HD_DIR / "results_v7_gate0.json"
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved -> {out_p}")


if __name__ == "__main__":
    main()
