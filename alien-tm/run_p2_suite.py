#!/usr/bin/env python3
"""
Pillar 2 Verification & Multi-Seed Benchmark Runner for alien_world_lm.c:
  1. Compiles alien_world_lm.c with -std=c99 -O3 -march=native -Wall -Wextra -Werror
  2. Verifies strict FP=0 (0 regex hits in C99 source, 0 FP CPU instructions in objdump -d)
  3. Verifies bit-exact determinism across two independent runs on seed 42
  4. Benchmarks seeds 42, 43, 44 across QA (ID 3-hop & OOD 6-hop), Hard-Veto Critic,
     and Microsecond Forward Rollout Search (1/2/OOD-3-key planning, incl. zero-heuristic BFS!)
  5. Archives full metrics, decompiled Prolog laws, and sample OOD 3-key English plan into
     results_p2_summary.json.
"""
import json
import os
import re
import subprocess
import sys

DIR = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(DIR, "alien_world_lm.c")
BIN = os.path.join(DIR, "alien_world_lm")
OUT_JSON = os.path.join(DIR, "results_p2_summary.json")

FP_SRC_RE = re.compile(r"\b(?:float|double|exp|log|tanh|sqrt)\b", re.IGNORECASE)
FP_ASM_RE = re.compile(
    r"\t(?:v?(?:add|sub|mul|div|sqrt|cvt|comi|ucomi|rcp|rsqrt|fmadd|fmsub|max|min)[sp][sd]"
    r"|f(?:add|sub|mul|div|ld|st|stp|com|comp|chs|abs|sqrt|sin|cos))"
)


def compile_and_verify():
    subprocess.check_call(
        ["gcc", "-std=c99", "-O3", "-march=native", "-Wall", "-Wextra", "-Werror", "-o", BIN, SRC]
    )
    src_text = open(SRC, "r", encoding="utf-8").read()
    src_hits = FP_SRC_RE.findall(src_text)
    asm = subprocess.check_output(["objdump", "-d", BIN], text=True)
    asm_hits = [l.strip() for l in asm.splitlines() if FP_ASM_RE.search(l)]
    assert len(src_hits) == 0, f"FP source hits: {src_hits}"
    assert len(asm_hits) == 0, f"FP asm hits: {asm_hits[:10]}"
    return {"fp_src_hits": len(src_hits), "fp_asm_hits": len(asm_hits)}


def run_once(seed, samples=0):
    out = subprocess.check_output([BIN, "--seed", str(seed), "--samples", str(samples)], text=True)
    return out


def parse_output(text):
    res = {"qa": {}, "veto": {}, "plan": [], "rules": [], "sample_plan": []}
    mode = None
    for line in text.splitlines():
        if line.startswith("ALIEN_MODEL_BYTES="):
            res["alien_model_bytes"] = int(line.split("=")[1])
        elif line.startswith("SURF_MODEL_BYTES="):
            res["surf_model_bytes"] = int(line.split("=")[1])
        elif line.startswith("ALIEN_TRAIN_MS="):
            res["alien_train_ms"] = int(line.split("=")[1])
        elif line.startswith("SURF_TRAIN_MS="):
            res["surf_train_ms"] = int(line.split("=")[1])
        elif line.startswith("WEIGHT_HASH="):
            res["weight_hash"] = line.split("=")[1].strip()
        elif line.startswith("QA["):
            m = re.match(
                r"QA\[(\w+)\] BINDER_BP=(\d+) \| Q1_WHERE\(Surf/K1/K8\)=(\d+)/(\d+)/(\d+) \| "
                r"Q2_NORTH2\+\(Surf/K1/K8\)=(\d+)/(\d+)/(\d+) \| Q3_REACH2\+\(Surf/K1/K8\)=(\d+)/(\d+)/(\d+) \| "
                r"Q4_CANGET_0SHOT\(K1/K8\)=(\d+)/(\d+) \| US_STORY\(Surf/K1/K8\)=(\d+)/(\d+)/(\d+) \| K8_TICKS_X100=(\d+)",
                line,
            )
            if m:
                k = m.group(1)
                res["qa"][k] = {
                    "binder_pct": int(m.group(2)) / 100.0,
                    "q1_where_pct": {"surf": int(m.group(3)) / 100.0, "k1": int(m.group(4)) / 100.0, "k8": int(m.group(5)) / 100.0},
                    "q2_north_pct": {"surf": int(m.group(6)) / 100.0, "k1": int(m.group(7)) / 100.0, "k8": int(m.group(8)) / 100.0},
                    "q3_reach_pct": {"surf": int(m.group(9)) / 100.0, "k1": int(m.group(10)) / 100.0, "k8": int(m.group(11)) / 100.0},
                    "q4_canget_0shot_pct": {"k1": int(m.group(12)) / 100.0, "k8": int(m.group(13)) / 100.0},
                    "us_per_story": {"surf": int(m.group(14)), "k1": int(m.group(15)), "k8": int(m.group(16))},
                    "k8_avg_ticks": int(m.group(17)) / 100.0,
                }
        elif line.startswith("VETO_BENCH "):
            m = re.match(
                r"VETO_BENCH BAL_BP=(\d+) TPR_BP=(\d+) TNR_BP=(\d+) \| "
                r"GEN_ONLY_VIOL_BP=(\d+) \((\d+)/(\d+)\) \| WITH_VETO_VIOL_BP=(\d+) \((\d+)/(\d+)\) \| US_PER_WORLD=(\d+)",
                line,
            )
            if m:
                res["veto"] = {
                    "bal_pct": int(m.group(1)) / 100.0,
                    "tpr_pct": int(m.group(2)) / 100.0,
                    "tnr_pct": int(m.group(3)) / 100.0,
                    "gen_only_viol_pct": int(m.group(4)) / 100.0,
                    "gen_only_viol_cnt": f"{m.group(5)}/{m.group(6)}",
                    "with_veto_viol_pct": int(m.group(7)) / 100.0,
                    "with_veto_viol_cnt": f"{m.group(8)}/{m.group(9)}",
                    "us_per_world": int(m.group(10)),
                }
        elif line.startswith("PLAN["):
            m = re.match(
                r"PLAN\[Keys=(\d+) ([^\]]+)\] SOLVED_BP=(\d+) \((\d+)/200\) ILLEGAL_BP=(\d+) "
                r"AVG_LEN_X10=(\d+) AVG_NODES_X10=(\d+) US_PER_PUZZLE=(\d+)",
                line,
            )
            if m:
                res["plan"].append(
                    {
                        "keys": int(m.group(1)),
                        "arm": m.group(2),
                        "solved_pct": int(m.group(3)) / 100.0,
                        "solved_cnt": int(m.group(4)),
                        "illegal_pct": int(m.group(5)) / 100.0,
                        "avg_len": int(m.group(6)) / 10.0,
                        "avg_nodes": int(m.group(7)) / 10.0,
                        "us_per_puzzle": int(m.group(8)),
                    }
                )
        elif line.startswith("--- DECOMPILED"):
            mode = "rules"
            res["rules"].append(line)
        elif line.startswith("--- SAMPLE OOD"):
            mode = "sample"
            res["sample_plan"].append(line)
        elif mode == "rules" and line.startswith("  ["):
            res["rules"].append(line)
        elif mode == "sample":
            res["sample_plan"].append(line)
    return res


def strip_timing(text):
    out = []
    for line in text.splitlines():
        if line.startswith(("ALIEN_TRAIN_MS=", "SURF_TRAIN_MS=")):
            continue
        line = re.sub(r"US_STORY\(Surf/K1/K8\)=\d+/\d+/\d+", "US_STORY=X", line)
        line = re.sub(r"US_PER_WORLD=\d+", "US_PER_WORLD=X", line)
        line = re.sub(r"US_PER_PUZZLE=\d+", "US_PER_PUZZLE=X", line)
        line = re.sub(r"latency=\d+ us", "latency=X us", line)
        out.append(line)
    return "\n".join(out)


def main():
    fp = compile_and_verify()
    print(f"FP=0 VERIFIED: {fp}")

    # Determinism check on seed 42
    raw42_a = run_once(42, samples=1)
    raw42_b = run_once(42, samples=1)
    assert strip_timing(raw42_a) == strip_timing(raw42_b), "DETERMINISM MISMATCH!"
    p42 = parse_output(raw42_a)
    print(f"DETERMINISM VERIFIED: WEIGHT_HASH={p42['weight_hash']}")

    seeds = [42, 43, 44]
    runs = {42: p42}
    for s in seeds[1:]:
        raw = run_once(s, samples=0)
        runs[s] = parse_output(raw)
        print(f"Seed {s}: hash={runs[s]['weight_hash']} OOD_Q2={runs[s]['qa']['OOD_6hop']['q2_north_pct']['k8']}% "
              f"OOD_Q3={runs[s]['qa']['OOD_6hop']['q3_reach_pct']['k8']}% VETO_VIOL={runs[s]['veto']['with_veto_viol_pct']}%")

    summary = {
        "fp_verification": fp,
        "determinism_verified": True,
        "determinism_weight_hash_seed42": p42["weight_hash"],
        "seeds": {str(k): v for k, v in runs.items()},
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved {OUT_JSON}\n")
    print(raw42_a)


if __name__ == "__main__":
    main()
