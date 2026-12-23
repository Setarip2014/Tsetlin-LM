#!/usr/bin/env python3
"""Pillar 1 Verification & Complete Benchmark Suite for bb_logic.c (0 FP, 0 Backprop)."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

ALIEN_DIR = Path(__file__).resolve().parent
SRC = ALIEN_DIR / "bb_logic.c"
BIN = ALIEN_DIR / "bb_logic"

FP_PATTERN = re.compile(r"\b(float|double|exp|log|tanh|sqrt)\b", re.IGNORECASE)
FP_ASM_PATTERN = re.compile(
    r"\b(addss|addsd|subss|subsd|mulss|mulsd|divss|divsd|sqrtss|sqrtsd|"
    r"cvtsi2ss|cvtsi2sd|cvtss2sd|cvtsd2ss|cvtss2si|cvtsd2si|cvttss2si|cvttsd2si|"
    r"ucomiss|ucomisd|comiss|comisd|fmadd|fmsub|fnmadd|fnmsub|"
    r"vaddss|vaddsd|vsubss|vsubsd|vmulss|vmulsd|vdivss|vdivsd|"
    r"vaddps|vaddpd|vsubps|vsubpd|vmulps|vmulpd|vdivps|vdivpd|fld|fstp|fadd|fmul)\b"
)


def verify_fp0() -> dict:
    hits = [f"{i}:{l.strip()}" for i, l in enumerate(SRC.read_text().splitlines(), 1) if FP_PATTERN.search(l)]
    assert not hits, f"FP=0 grep failed: {hits[:5]}"
    asm = subprocess.run(["objdump", "-d", str(BIN)], cwd=str(ALIEN_DIR), capture_output=True, text=True, check=True).stdout
    ahits = []
    for ln in asm.splitlines():
        parts = ln.split("\t")
        if len(parts) >= 3 and parts[2].strip():
            mnem = parts[2].strip().split()[0]
            if FP_ASM_PATTERN.fullmatch(mnem):
                ahits.append(ln.strip())
    assert not ahits, f"FP asm instructions found: {ahits[:5]}"
    return {"grep_matches": 0, "fp_asm_instructions": 0}


def run_bb(args: list[str]) -> dict:
    cmd = ["taskset", "-c", "0", str(BIN)] + args
    out = subprocess.run(cmd, cwd=str(ALIEN_DIR), capture_output=True, text=True, check=True).stdout
    rec: dict = {"args": args, "evals": {}, "rules": {}, "meta": {}}
    cur_head = None
    for line in out.splitlines():
        s = line.strip()
        if s.startswith("EVAL["):
            m = re.match(r"EVAL\[([^\]]+)\]\s+(.*)", s)
            if m:
                tag, rest = m.group(1), m.group(2)
                kv = {}
                for tok in rest.split():
                    if "=" in tok:
                        k, v = tok.split("=", 1)
                        if k == "DEPTH_REC":
                            kv[k] = v
                        else:
                            kv[k] = int(v)
                kv["bal_pct"] = round(kv.get("BAL_BP", 0) / 100.0, 2)
                kv["f1_pct"] = round(kv.get("F1_BP", 0) / 100.0, 2)
                kv["tpr_pct"] = round(kv.get("TPR_BP", 0) / 100.0, 2)
                kv["tnr_pct"] = round(kv.get("TNR_BP", 0) / 100.0, 2)
                kv["ticks"] = round(kv.get("TICKS_X100", 0) / 100.0, 2)
                kv["us_per_world"] = round(kv.get("US_X10", 0) / 10.0, 1)
                rec["evals"][tag] = kv
        elif s.startswith("DECOMPILED_HEAD="):
            cur_head = s.split("=", 1)[1]
            rec["rules"][cur_head] = []
        elif s.startswith("RULE[") and cur_head is not None:
            rec["rules"][cur_head].append(s)
        elif "=" in s and not s.startswith("---"):
            k, v = s.split("=", 1)
            rec["meta"][k] = v
    return rec


def main() -> None:
    fp0 = verify_fp0()
    print(f"PASS FP=0: {fp0}")

    # Determinism check
    d1 = run_bb(["--task", "e2e_reach", "--train-worlds", "200", "--epochs", "2", "--train-k", "6", "--credit", "0", "--seed", "42"])
    d2 = run_bb(["--task", "e2e_reach", "--train-worlds", "200", "--epochs", "2", "--train-k", "6", "--credit", "0", "--seed", "42"])
    assert d1["meta"]["WEIGHT_HASH"] == d2["meta"]["WEIGHT_HASH"], "Determinism WEIGHT_HASH mismatch!"
    assert d1["evals"]["E2E_OOD20_K16"]["BAL_BP"] == d2["evals"]["E2E_OOD20_K16"]["BAL_BP"], "Determinism BAL_BP mismatch!"
    print(f"PASS Determinism: HASH={d1['meta']['WEIGHT_HASH']}")

    summary = {"fp0": fp0, "determinism_hash": d1["meta"]["WEIGHT_HASH"], "experiments": {}}

    # 1.1 Multi-Predicate Fixed-Point Logic (epochs=6)
    ml = run_bb(["--task", "multi_logic", "--train-worlds", "800", "--epochs", "6", "--clauses", "32", "--seed", "42"])
    summary["experiments"]["multi_logic"] = ml
    print(
        f"[1.1 multi_logic] {ml['meta']['MODEL_BYTES']}B | "
        f"Reach OOD28 K1={ml['evals']['Reachable_OOD28_K1']['bal_pct']}% -> K16={ml['evals']['Reachable_OOD28_K16']['bal_pct']}% | "
        f"NorthOf OOD28 K1={ml['evals']['NorthOf_OOD28_K1']['bal_pct']}% -> K16={ml['evals']['NorthOf_OOD28_K16']['bal_pct']}% | "
        f"NorthEast OOD12 K1={ml['evals']['NorthEastOf_OOD12_K1']['bal_pct']}% -> K16={ml['evals']['NorthEastOf_OOD12_K16']['bal_pct']}% | "
        f"HasAccess OOD28 K1={ml['evals']['HasAccess_OOD28_K1']['bal_pct']}% -> K16={ml['evals']['HasAccess_OOD28_K16']['bal_pct']}%"
    )

    # 1.2 End-to-End Outcome-Only Reachability (ZERO intermediate labels)
    e2e_k1 = run_bb(["--task", "e2e_reach", "--train-worlds", "800", "--epochs", "5", "--train-k", "1", "--credit", "0", "--clauses", "32", "--seed", "42"])
    e2e_k6 = run_bb(["--task", "e2e_reach", "--train-worlds", "800", "--epochs", "5", "--train-k", "6", "--credit", "0", "--clauses", "32", "--seed", "42"])
    summary["experiments"]["e2e_reach_k1"] = e2e_k1
    summary["experiments"]["e2e_reach_k6"] = e2e_k6
    print(
        f"[1.2 e2e_reach]   {e2e_k6['meta']['MODEL_BYTES']}B | "
        f"TrainK=1 OOD20(K1)={e2e_k1['evals']['E2E_OOD20_K1']['bal_pct']}% (F1={e2e_k1['evals']['E2E_OOD20_K1']['f1_pct']}%) | "
        f"TrainK=6 OOD20(K1->K16)={e2e_k6['evals']['E2E_OOD20_K1']['bal_pct']}% -> {e2e_k6['evals']['E2E_OOD20_K16']['bal_pct']}% "
        f"(F1={e2e_k6['evals']['E2E_OOD20_K16']['f1_pct']}%, FP={e2e_k6['evals']['E2E_OOD20_K16']['FP']})"
    )

    # 1.3 Latent Predicate Invention (Shortcut-Proof RBG)
    rbg_h0 = run_bb(["--task", "latent_rbg", "--train-worlds", "1000", "--epochs", "6", "--hidden", "0", "--latent-mode", "0", "--clauses", "32", "--seed", "42"])
    rbg_dfa = run_bb(["--task", "latent_rbg", "--train-worlds", "1000", "--epochs", "6", "--hidden", "2", "--latent-mode", "1", "--clauses", "32", "--seed", "42"])
    rbg_cf = run_bb(["--task", "latent_rbg", "--train-worlds", "1000", "--epochs", "6", "--hidden", "2", "--latent-mode", "3", "--clauses", "32", "--seed", "42"])
    rbg_abd = run_bb(["--task", "latent_rbg", "--train-worlds", "1000", "--epochs", "6", "--hidden", "2", "--latent-mode", "2", "--clauses", "32", "--seed", "42"])
    rbg_ws_seeds = []
    for s in (42, 43, 44, 45, 46):
        rbg_ws_seeds.append(
            run_bb(["--task", "latent_rbg", "--train-worlds", "1000", "--epochs", "12", "--hidden", "2", "--latent-mode", "4", "--clauses", "32", "--seed", str(s)])
        )
    summary["experiments"]["latent_rbg_h0"] = rbg_h0
    summary["experiments"]["latent_rbg_dfa"] = rbg_dfa
    summary["experiments"]["latent_rbg_cf"] = rbg_cf
    summary["experiments"]["latent_rbg_abduct_s42"] = rbg_abd
    summary["experiments"]["latent_rbg_wakesleep_5seeds"] = rbg_ws_seeds
    ws_bals = [r["evals"]["LAT_OOD16_K10"]["bal_pct"] for r in rbg_ws_seeds]
    ws_f1s = [r["evals"]["LAT_OOD16_K10"]["f1_pct"] for r in rbg_ws_seeds]
    print(
        f"[1.3 latent_rbg]  OOD16 K10 BalAcc(F1): H=0={rbg_h0['evals']['LAT_OOD16_K10']['bal_pct']}%({rbg_h0['evals']['LAT_OOD16_K10']['f1_pct']}%) | "
        f"DFA={rbg_dfa['evals']['LAT_OOD16_K10']['bal_pct']}%({rbg_dfa['evals']['LAT_OOD16_K10']['f1_pct']}%) | "
        f"CF={rbg_cf['evals']['LAT_OOD16_K10']['bal_pct']}%({rbg_cf['evals']['LAT_OOD16_K10']['f1_pct']}%) | "
        f"WakeSleep+Abduct 5-seed={ws_bals} (mean={round(sum(ws_bals)/5,2)}%, best={max(ws_bals)}%/F1={max(ws_f1s)}%)"
    )

    # 1.4 Defeasible Non-Monotone Logic & Live Retraction
    def_m1 = run_bb(["--task", "defeasible", "--train-worlds", "800", "--epochs", "6", "--monotone", "1", "--clauses", "32", "--seed", "42"])
    def_m0 = run_bb(["--task", "defeasible", "--train-worlds", "800", "--epochs", "6", "--monotone", "0", "--clauses", "32", "--seed", "42"])
    summary["experiments"]["defeasible_monotone"] = def_m1
    summary["experiments"]["defeasible_nonmonotone"] = def_m0
    print(
        f"[1.4 defeasible]  {def_m0['meta']['MODEL_BYTES']}B | Passable={def_m0['evals']['Passable_ID8_K1']['bal_pct']}% | "
        f"CanReach OOD16 K1={def_m0['evals']['CanReachDef_OOD16_K1']['bal_pct']}% -> K16={def_m0['evals']['CanReachDef_OOD16_K16']['bal_pct']}% | "
        f"Retraction F1: mono={def_m1['evals']['Retraction_OOD16_K16']['f1_pct']}% (FP={def_m1['evals']['Retraction_OOD16_K16']['FP']}) vs "
        f"non-mono={def_m0['evals']['Retraction_OOD16_K16']['f1_pct']}% (FP={def_m0['evals']['Retraction_OOD16_K16']['FP']})"
    )

    # 1.5 Propositional Control
    prop = run_bb(["--task", "prop_ctrl", "--train-worlds", "800", "--epochs", "5", "--seed", "42"])
    summary["experiments"]["prop_ctrl"] = prop
    print(
        f"[1.5 prop_ctrl]   {prop['meta']['MODEL_BYTES']}B (22x larger!) | "
        f"NorthOf ID8={prop['evals']['Prop_NorthOf_ID8_K1']['bal_pct']}% | "
        f"OODDepth8={prop['evals']['Prop_NorthOf_OODDepth8_K1']['bal_pct']}% (cannot run N>8)"
    )

    out_p = ALIEN_DIR / "results_p1_summary.json"
    out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Saved -> {out_p}")


if __name__ == "__main__":
    main()
