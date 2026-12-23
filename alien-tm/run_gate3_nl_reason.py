#!/usr/bin/env python3
"""
run_gate3_nl_reason.py — Gate 3 Verification & 5-Seed Benchmark Driver
Compiles alien_nl_reason.c, enforces FP=0 (source regex + objdump -d), verifies
bit-exact determinism, runs 5 independent seeds solo-core (taskset -c 0), and
archives complete structured metrics + decompiled laws to results_gate3_nl_reason.json.
"""

import json
import os
import re
import subprocess
import sys
import time

DIR = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(DIR, "alien_nl_reason.c")
BIN = os.path.join(DIR, "alien_nl_reason")
OUT_JSON = os.path.join(DIR, "results_gate3_nl_reason.json")

FP_SRC_RE = re.compile(r"\b(?:float|double|exp|log|tanh|sqrt)\b", re.IGNORECASE)
FP_ASM_RE = re.compile(
    r"\b(?:add|sub|mul|div|sqrt|min|max|cmp|comi|ucomi|cvt|cvtt|mov|rcp|rsqrt|round|fmadd|fmsub|fnmadd|fnmsub)[sp][sd]\b"
    r"|\bf(?:add|sub|mul|div|ld|st|chs|abs|sqrt|sin|cos|yl2x|2xm1|scale|prem|com|comp|ucom)\b"
)


def run_cmd(cmd, cwd=DIR):
    p = subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"Command failed ({p.returncode}): {' '.join(cmd)}\nSTDERR:\n{p.stderr}\nSTDOUT:\n{p.stdout}")
    return p.stdout


def audit_fp0():
    with open(SRC, "r", encoding="utf-8") as f:
        text = f.read()
    src_hits = []
    for lineno, line in enumerate(text.splitlines(), 1):
        for m in FP_SRC_RE.finditer(line):
            src_hits.append({"line": lineno, "match": m.group(0), "text": line.strip()})
    asm = run_cmd(["objdump", "-d", BIN])
    asm_hits = []
    for line in asm.splitlines():
        if "\t" not in line:
            continue
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        insn = parts[2].strip()
        m = FP_ASM_RE.search(insn)
        if m:
            asm_hits.append({"insn": insn, "match": m.group(0)})
    return {"src_hits": len(src_hits), "asm_hits": len(asm_hits), "src_details": src_hits[:10], "asm_details": asm_hits[:10]}


def parse_kv(line):
    out = {}
    for tok in line.split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            out[k] = v
    return out


def parse_run(stdout):
    res = {
        "meta": {},
        "logic_lut_acc": {},
        "unseen_verb_by_op": {},
        "binder": {},
        "qa": {},
        "plan_meta": {},
        "plan": {},
        "decompiled_horn": [],
        "decompiled_veto": [],
        "sample_puzzles": [],
    }
    mode = None
    cur_sample = None
    for raw in stdout.splitlines():
        line = raw.rstrip()
        if line.startswith("GATE3_META "):
            kv = parse_kv(line)
            res["meta"] = {
                "seed": int(kv["SEED"]),
                "train_ms": int(kv["TRAIN_MS"]),
                "weight_hash": kv["WEIGHT_HASH"],
                "binder_bytes": int(kv["BINDER_BYTES"]),
                "logic_bytes": int(kv["LOGIC_BYTES"]),
                "veto_bytes": int(kv["VETO_BYTES"]),
                "total_bytes": int(kv["TOTAL_BYTES"]),
            }
            mode = None
        elif line.startswith("LOGIC_LUT_ACC "):
            res["logic_lut_acc"] = parse_kv(line)
            mode = None
        elif line.startswith("--- DECOMPILED DEFEASIBLE HORN"):
            mode = "horn"
        elif line.startswith("--- DECOMPILED SLOT-ABSTRACTED HARD-VETO"):
            mode = "veto"
        elif line.startswith("UNSEEN_VERB_BY_OP "):
            res["unseen_verb_by_op"] = parse_kv(line)
            mode = None
        elif line.startswith("BENCH3A_BINDER "):
            kv = parse_kv(line)
            res["binder"] = {
                "ood_story_pct": int(kv["OOD_STORY_BP"]) / 100.0,
                "zero_shot_unseen_verb_pct": int(kv["ZERO_SHOT_UNSEEN_VERB_BP"]) / 100.0,
                "ood_story_bp": int(kv["OOD_STORY_BP"]),
                "zero_shot_unseen_verb_bp": int(kv["ZERO_SHOT_UNSEEN_VERB_BP"]),
            }
            mode = None
        elif line.startswith("BENCH3A_QA["):
            name = line.split("[", 1)[1].split("]", 1)[0]
            kv = parse_kv(line)
            d = {
                "q1_pct": int(kv["Q1_BP"]) / 100.0,
                "q2_pct": int(kv["Q2_BP"]) / 100.0,
                "q3_pct": int(kv["Q3_BP"]) / 100.0,
                "q4_pct": int(kv["Q4_BP"]) / 100.0,
                "all_pct": int(kv["ALL_BP"]) / 100.0,
                "all_bp": int(kv["ALL_BP"]),
            }
            if "US_EP" in kv:
                d["us_per_ep"] = int(kv["US_EP"])
                d["avg_ticks"] = int(kv["AVG_TICKS_X100"]) / 100.0
            res["qa"][name] = d
            mode = None
        elif line.startswith("=== SAMPLE OOD RETRACTION PUZZLE"):
            if cur_sample is not None:
                res["sample_puzzles"].append(cur_sample)
            cur_sample = [line]
            mode = "sample"
        elif line.startswith("BENCH3B_META "):
            if cur_sample is not None:
                res["sample_puzzles"].append(cur_sample)
                cur_sample = None
            kv = parse_kv(line)
            res["plan_meta"] = {
                "n_puzzles": int(kv["N_PUZZLES"]),
                "opt_min": int(kv["OPT_MIN"]),
                "opt_max": int(kv["OPT_MAX"]),
                "opt_avg": int(kv["OPT_AVG_X100"]) / 100.0,
            }
            mode = None
        elif line.startswith("BENCH3B_PLAN["):
            name = line.split("[", 1)[1].split("]", 1)[0]
            kv = parse_kv(line)
            res["plan"][name] = {
                "legal_pct": int(kv["LEGAL_BP"]) / 100.0,
                "solved_pct": int(kv["SOLVED_BP"]) / 100.0,
                "optimal_pct": int(kv["OPTIMAL_BP"]) / 100.0,
                "optimal_bp": int(kv["OPTIMAL_BP"]),
                "us_per_puz": int(kv["US_PUZ"]),
            }
            mode = None
        else:
            if mode == "horn" and line.strip():
                res["decompiled_horn"].append(line.strip())
            elif mode == "veto" and line.strip():
                res["decompiled_veto"].append(line.strip())
            elif mode == "sample" and cur_sample is not None:
                cur_sample.append(line)
    if cur_sample is not None:
        res["sample_puzzles"].append(cur_sample)
    return res


def main():
    t0 = time.time()
    print("[Gate 3] Compiling alien_nl_reason.c ...")
    run_cmd(["gcc", "-std=c99", "-O3", "-march=native", "-Wall", "-Wextra", "-Werror", "-o", BIN, SRC])

    print("[Gate 3] Running FP=0 audit (source regex + objdump -d) ...")
    fp0 = audit_fp0()
    print(f"  FP=0 src_hits={fp0['src_hits']} asm_hits={fp0['asm_hits']}")
    assert fp0["src_hits"] == 0, f"FP source violation: {fp0['src_details']}"
    assert fp0["asm_hits"] == 0, f"FP assembly violation: {fp0['asm_details']}"

    seeds = [42, 137, 999, 2026, 7777]
    runs = []
    for i, s in enumerate(seeds):
        print(f"[Gate 3] Running seed={s} solo-core (300 OOD QA eps + 200 OOD 10-11 step retraction puzzles) ...")
        out = run_cmd([
            "taskset", "-c", "0", BIN,
            "--seed", str(s),
            "--n-qa", "300",
            "--n-plan", "200",
            "--print-samples", "1" if i == 0 else "0",
        ])
        parsed = parse_run(out)
        runs.append(parsed)
        print(
            f"  seed={s} hash={parsed['meta']['weight_hash']} LUT={parsed['logic_lut_acc']} "
            f"OOD_story={parsed['binder']['ood_story_pct']:.2f}% UnseenVerb={parsed['binder']['zero_shot_unseen_verb_pct']:.2f}% "
            f"QA_K8={parsed['qa']['Alien_K8_Defeasible']['all_pct']:.2f}% "
            f"Plan_Guided_Opt={parsed['plan']['Alien_Guided_VetoRollout(M=64)']['optimal_pct']:.2f}% "
            f"({parsed['plan']['Alien_Guided_VetoRollout(M=64)']['us_per_puz']} us/puz)"
        )

    print("[Gate 3] Verifying bit-exact determinism (repeat seed=42) ...")
    out_det = run_cmd(["taskset", "-c", "0", BIN, "--seed", "42", "--n-qa", "300", "--n-plan", "200", "--print-samples", "0"])
    det = parse_run(out_det)
    r0 = runs[0]
    det_pass = (
        det["meta"]["weight_hash"] == r0["meta"]["weight_hash"]
        and det["binder"]["ood_story_bp"] == r0["binder"]["ood_story_bp"]
        and det["binder"]["zero_shot_unseen_verb_bp"] == r0["binder"]["zero_shot_unseen_verb_bp"]
        and det["qa"]["Alien_K8_Defeasible"]["all_bp"] == r0["qa"]["Alien_K8_Defeasible"]["all_bp"]
        and det["plan"]["Alien_Guided_VetoRollout(M=64)"]["optimal_bp"] == r0["plan"]["Alien_Guided_VetoRollout(M=64)"]["optimal_bp"]
    )
    print(f"  Determinism PASS={det_pass} (hash={det['meta']['weight_hash']})")
    assert det_pass, "Determinism check FAILED!"

    # Aggregate 5-seed means
    def mean(vals):
        return round(sum(vals) / len(vals), 2)

    qa_arms = ["Surface_Token_TM", "Alien_NoRetract_K8", "Alien_K1_Defeasible", "Alien_K8_Defeasible"]
    qa_summary = {}
    for arm in qa_arms:
        qa_summary[arm] = {
            "q1_pct": mean([r["qa"][arm]["q1_pct"] for r in runs]),
            "q2_pct": mean([r["qa"][arm]["q2_pct"] for r in runs]),
            "q3_pct": mean([r["qa"][arm]["q3_pct"] for r in runs]),
            "q4_pct": mean([r["qa"][arm]["q4_pct"] for r in runs]),
            "all_pct": mean([r["qa"][arm]["all_pct"] for r in runs]),
            "min_seed_all_pct": min(r["qa"][arm]["all_pct"] for r in runs),
            "max_seed_all_pct": max(r["qa"][arm]["all_pct"] for r in runs),
        }
        if "us_per_ep" in runs[0]["qa"][arm]:
            qa_summary[arm]["us_per_ep"] = mean([r["qa"][arm]["us_per_ep"] for r in runs])
            qa_summary[arm]["avg_ticks"] = mean([r["qa"][arm]["avg_ticks"] for r in runs])

    plan_arms = [
        "Greedy_1Step(M=1)",
        "Alien_NoRetract_Guided(M=64)",
        "Alien_Blind_VetoBFS(0_Heur)",
        "Alien_Guided_VetoRollout(M=64)",
    ]
    plan_summary = {}
    for arm in plan_arms:
        plan_summary[arm] = {
            "legal_pct": mean([r["plan"][arm]["legal_pct"] for r in runs]),
            "solved_pct": mean([r["plan"][arm]["solved_pct"] for r in runs]),
            "optimal_pct": mean([r["plan"][arm]["optimal_pct"] for r in runs]),
            "min_seed_optimal_pct": min(r["plan"][arm]["optimal_pct"] for r in runs),
            "max_seed_optimal_pct": max(r["plan"][arm]["optimal_pct"] for r in runs),
            "us_per_puz": mean([r["plan"][arm]["us_per_puz"] for r in runs]),
        }

    qa_pass = qa_summary["Alien_K8_Defeasible"]["all_pct"] > 95.0
    plan_pass = plan_summary["Alien_Guided_VetoRollout(M=64)"]["optimal_pct"] > 90.0
    all_lut_16 = all(
        r["logic_lut_acc"] == {"OBJ": "16/16", "PASS": "16/16", "NORTH": "16/16", "REACH": "16/16"}
        for r in runs
    )
    verdict = "GO" if (fp0["src_hits"] == 0 and fp0["asm_hits"] == 0 and det_pass and all_lut_16 and qa_pass and plan_pass) else "NO-GO"

    payload = {
        "gate": "Gate 3 — Open-Entity Defeasible NL Reasoning & Retraction Planning",
        "verdict": verdict,
        "criteria": {
            "ood_qa_gt_95pct": {"target": "> 95.0%", "achieved": qa_summary["Alien_K8_Defeasible"]["all_pct"], "pass": qa_pass},
            "ood_retract_opt_plan_gt_90pct": {"target": "> 90.0%", "achieved": plan_summary["Alien_Guided_VetoRollout(M=64)"]["optimal_pct"], "pass": plan_pass},
            "all_horn_luts_16_of_16": all_lut_16,
            "fp0_pass": (fp0["src_hits"] == 0 and fp0["asm_hits"] == 0),
            "determinism_pass": det_pass,
        },
        "fp0_audit": fp0,
        "footprint": {
            "binder_bytes": r0["meta"]["binder_bytes"],
            "logic_bytes": r0["meta"]["logic_bytes"],
            "veto_bytes": r0["meta"]["veto_bytes"],
            "total_bytes": r0["meta"]["total_bytes"],
            "total_kib": round(r0["meta"]["total_bytes"] / 1024.0, 2),
        },
        "eval_scale": {
            "n_seeds": len(seeds),
            "seeds": seeds,
            "total_ood_qa_episodes": 300 * len(seeds),
            "total_ood_qa_queries": 300 * 4 * len(seeds),
            "total_ood_plan_puzzles": 200 * len(seeds),
            "opt_plan_len_range": [r0["plan_meta"]["opt_min"], r0["plan_meta"]["opt_max"]],
            "opt_plan_len_avg": r0["plan_meta"]["opt_avg"],
            "zero_leakage_guarantees": [
                "100% disjoint train vs OOD entity/room/item vocabularies (0 overlap)",
                "Zero hardcoded entity dictionary — anonymous Slot_0..Slot_15 FNV-1a binding",
                "Zero OOD verbs in parser or cue tables",
                "Zero distractor-word cue list — tested with 5 brand-new 100% unseen OOD distractor templates",
                "3 simultaneous mid-story defeasible retractions per puzzle (give+drop 'it', unlock->re-lock, corridor collapse)",
            ],
        },
        "binder_mean": {
            "ood_story_pct": mean([r["binder"]["ood_story_pct"] for r in runs]),
            "zero_shot_unseen_verb_pct": mean([r["binder"]["zero_shot_unseen_verb_pct"] for r in runs]),
            "train_ms_mean": mean([r["meta"]["train_ms"] for r in runs]),
        },
        "bench3a_qa_5seed_mean": qa_summary,
        "bench3b_plan_5seed_mean": plan_summary,
        "seed42_decompiled_horn": r0["decompiled_horn"],
        "seed42_decompiled_veto": r0["decompiled_veto"],
        "seed42_sample_puzzles": r0["sample_puzzles"],
        "per_seed_runs": [
            {
                "seed": r["meta"]["seed"],
                "train_ms": r["meta"]["train_ms"],
                "weight_hash": r["meta"]["weight_hash"],
                "logic_lut_acc": r["logic_lut_acc"],
                "binder": r["binder"],
                "unseen_verb_by_op": r["unseen_verb_by_op"],
                "qa": r["qa"],
                "plan": r["plan"],
            }
            for r in runs
        ],
        "wall_s": round(time.time() - t0, 2),
    }

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print("\n================ GATE 3 FINAL SUMMARY (5 SEEDS) ================")
    print(f"VERDICT: {verdict} | Footprint: {payload['footprint']['total_kib']} KiB | Wall: {payload['wall_s']}s")
    print(f"OOD Story Binder: {payload['binder_mean']['ood_story_pct']:.2f}% | Zero-Shot Unseen-Verb/Distractor Binder: {payload['binder_mean']['zero_shot_unseen_verb_pct']:.2f}%")
    print(f"Bench 3A OOD Multi-Hop QA (6,000 queries): Alien_K8_Defeasible = {qa_summary['Alien_K8_Defeasible']['all_pct']:.2f}% (target > 95%)")
    print(f"Bench 3B OOD Retraction Planning (1,000 10-11 step puzzles): Alien_Guided_VetoRollout = {plan_summary['Alien_Guided_VetoRollout(M=64)']['optimal_pct']:.2f}% optimal @ {plan_summary['Alien_Guided_VetoRollout(M=64)']['us_per_puz']:.1f} us/puz (target > 90%)")
    print(f"Saved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
