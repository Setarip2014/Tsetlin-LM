#!/usr/bin/env python3
"""
run_gate2_unified.py — Gate 2 Viability Suite Driver & Verifier
Open-Slot Entity Blackboard + Frozen 5.12 MiB HD-TM v8 + Dual Pure-Tsetlin Critics
on 100 Held-Out Real TinyStories BPE-512 Val Stories.

Verifies:
  1. Strict FP=0 (0 source regex hits in alien_unified.c & bpe512_morph.h, 0 FP CPU insns in objdump -d)
  2. Gate 0 bit-exact frozen HD-TM v8 checkpoint verification (WEIGHT_HASH & Val-100K LOSS_Q32)
  3. Bit-exact determinism across two runs (CRITIC_HASH and all 5 arm output HASHes match identically)
  4. Full 100-story solo-core (taskset -c 0) 5-arm ablation + Human Val Reference
  5. Decodes real BPE-512 English side-by-side stories via spm_bpe512.model
  6. Evaluates Gate 2 GO/NO-GO criterion & archives to results_gate2_unified.json
"""

import json
import os
import re
import subprocess
import sys
import time
import sentencepiece as spm

BASE = os.path.dirname(os.path.abspath(__file__))
BIN  = os.path.join(BASE, "alien_unified")
SRC  = os.path.join(BASE, "alien_unified.c")
HDR  = os.path.join(BASE, "bpe512_morph.h")
SPM  = os.path.join(BASE, "..", "hd-tm", "data", "spm_bpe512.model")
OUT  = os.path.join(BASE, "results_gate2_unified.json")


def compile_and_check_fp():
    cmd = ["gcc", "-std=c99", "-O3", "-march=native", "-I../hd-tm",
           "-Wall", "-Wextra", "-Werror", "-o", BIN, SRC]
    subprocess.run(cmd, cwd=BASE, check=True)

    pat = re.compile(r"\b(?:float|double|exp|log|tanh|sqrt)\b", re.I)
    src_hits = {}
    for fn in [SRC, HDR]:
        hits = pat.findall(open(fn).read())
        src_hits[os.path.basename(fn)] = len(hits)
        assert len(hits) == 0, f"FP violation in {fn}: {hits[:5]}"

    asm = subprocess.check_output(["objdump", "-d", BIN], text=True)
    fp_re = re.compile(
        r"\t(?:v?(?:add|sub|mul|div|sqrt|cvt|comi|ucomi|min|max|fmadd|fmsub|fnmadd|fnmsub)(?:ss|sd|ps|pd)|fld|fst|fadd|fsub|fmul|fdiv)\b"
    )
    fp_insns = [ln.strip() for ln in asm.splitlines() if fp_re.search(ln)]
    assert len(fp_insns) == 0, f"FP CPU insns found: {fp_insns[:5]}"
    return {"source_hits": src_hits, "asm_fp_insns": len(fp_insns), "passed": True}


def parse_output(text, sp):
    res = {
        "meta": {},
        "gate0": {},
        "critics": {},
        "flu_rules": [],
        "bb_rules": [],
        "arms": [],
        "samples": [],
    }
    mode_rules = None
    for ln in text.splitlines():
        if ln.startswith("V8_CKPT_BYTES="):
            res["meta"]["v8_ckpt_bytes"] = int(ln.split("=")[1])
        elif ln.startswith("V8_WEIGHT_HASH="):
            res["meta"]["v8_weight_hash"] = ln.split("=")[1]
        elif ln.startswith("BB_STRUCT_BYTES="):
            res["meta"]["bb_struct_bytes"] = int(ln.split("=")[1])
        elif ln.startswith("GATE0_VAL_LOSS_Q32="):
            m = re.match(r"GATE0_VAL_LOSS_Q32=(\d+) GATE0_US_X100=(\d+)", ln)
            if m:
                res["gate0"]["val_loss_q32"] = int(m.group(1))
                res["gate0"]["val_us_per_tok"] = round(int(m.group(2)) / 100.0, 2)
        elif ln.startswith("CRITIC_TRAIN_MS="):
            for kv in ln.split():
                k, v = kv.split("=")
                res["critics"][k.lower()] = v if v.startswith("0x") else int(v)
        elif ln.startswith(("FLU_CRITIC_VAL ", "DUAL_CRITIC_VAL ")):
            tag = "flu_val" if ln.startswith("FLU_") else "dual_val"
            d = {}
            for tok in ln.split()[1:]:
                if "=" in tok:
                    k, v = tok.split("=")
                    d[k.lower()] = round(int(v) / 100.0, 2) if k.endswith("_BP") or k in ("LOOP","STUT","SPLICE","PUNCT","UNGR","RESTART","PCLASH") else int(v)
            res["critics"][tag] = d
        elif "DECOMPILED FLUENCY HARD-VETO LAWS" in ln:
            mode_rules = "flu"
        elif "DECOMPILED ENTITY-BLACKBOARD HARD-VETO LAWS" in ln:
            mode_rules = "bb"
        elif ln.startswith("  [") and "HARD_VETO]" in ln:
            if mode_rules == "flu":
                res["flu_rules"].append(ln.strip())
            elif mode_rules == "bb":
                res["bb_rules"].append(ln.strip())
        elif ln.startswith("VAL_STORIES="):
            mode_rules = None
            for kv in ln.split():
                k, v = kv.split("=")
                res["meta"][k.lower()] = int(v)
        elif ln.startswith("GATE2_ARM["):
            m = re.match(r"GATE2_ARM\[(.*?)\] (.*)", ln)
            if m:
                arm = {"arm": m.group(1)}
                for kv in m.group(2).split():
                    k, v = kv.split("=")
                    if k == "NLL_MB":
                        arm["nll_bits_per_tok"] = round(int(v) / 1000.0, 3)
                    elif k.endswith("_BP"):
                        arm[k[:-3].lower() + "_pct"] = round(int(v) / 100.0, 2)
                    elif k == "US_TOK":
                        arm["us_per_tok"] = int(v)
                        arm["tok_per_s"] = round(1e6 / int(v), 1) if int(v) > 0 else 0.0
                    elif k == "MS_STORY_X10":
                        arm["ms_per_story"] = round(int(v) / 10.0, 1)
                    elif k == "HASH":
                        arm["hash"] = v
                res["arms"].append(arm)
        elif ln.startswith("SAMPLE_G2["):
            m = re.match(r"SAMPLE_G2\[s=(\d+) arm=(\S+) (.*?)\] PROMPT: (.*?) \| GEN: (.*)", ln)
            if m:
                p_ids = [int(x) for x in m.group(4).split()]
                g_ids = [int(x) for x in m.group(5).split()]
                meta_d = {}
                for kv in m.group(3).split():
                    k, v = kv.split("=")
                    meta_d[k] = int(v)
                res["samples"].append({
                    "story_idx": int(m.group(1)),
                    "arm": m.group(2),
                    "flags": meta_d,
                    "prompt_text": sp.decode(p_ids),
                    "gen_text": sp.decode(g_ids),
                })
    return res


def main():
    sp = spm.SentencePieceProcessor(model_file=SPM)
    print("[1/4] Compiling alien_unified.c and verifying strict FP=0...")
    fp_info = compile_and_check_fp()
    print("  FP=0 PASS:", fp_info)

    print("[2/4] Running Gate 2 FULL 100-story solo-core (taskset -c 0) ablation + Gate 0 verify...")
    t0 = time.time()
    out_main = subprocess.check_output(
        ["taskset", "-c", "0", BIN, "--n-stories", "100", "--seed", "42", "--skip-gate0", "0", "--print-toks", "1"],
        cwd=BASE, text=True
    )
    wall_s = round(time.time() - t0, 1)
    parsed = parse_output(out_main, sp)
    print(f"  Completed 100 stories in {wall_s}s!")

    print("[3/4] Running bit-exact determinism verification (25-story repeat run, seed=42)...")
    out_d1 = subprocess.check_output(
        ["taskset", "-c", "0", BIN, "--n-stories", "25", "--seed", "42", "--skip-gate0", "1", "--print-toks", "0"],
        cwd=BASE, text=True
    )
    out_d2 = subprocess.check_output(
        ["taskset", "-c", "0", BIN, "--n-stories", "25", "--seed", "42", "--skip-gate0", "1", "--print-toks", "0"],
        cwd=BASE, text=True
    )
    p1, p2 = parse_output(out_d1, sp), parse_output(out_d2, sp)
    det_critic = (p1["critics"]["critic_hash"] == p2["critics"]["critic_hash"] == parsed["critics"]["critic_hash"])
    det_arms = all(a["hash"] == b["hash"] for a, b in zip(p1["arms"], p2["arms"]))
    det_ok = bool(det_critic and det_arms)
    print(f"  Determinism PASS={det_ok} (critic_hash={parsed['critics']['critic_hash']})")
    assert det_ok, "Determinism check failed!"

    # Evaluate Gate 2 Hard GO/NO-GO criteria
    arms_by_name = {a["arm"]: a for a in parsed["arms"]}
    p3   = arms_by_name["P3_Rollout_HardVeto(M=32)"]
    veto = arms_by_name["Unified_BB_VetoOnly(M=32)"]
    full = arms_by_name["Unified_BB_Full(M=32)"]

    veto_go = (
        veto["any_drift_pct"] < p3["any_drift_pct"] - 30.0
        and veto["ungr_pct"] < p3["ungr_pct"] - 20.0
        and veto["nll_bits_per_tok"] <= 1.75
        and veto["rep3_pct"] < 2.5
    )
    full_go = (
        full["any_drift_pct"] < p3["any_drift_pct"] - 30.0
        and full["ungr_pct"] < p3["ungr_pct"] - 20.0
        and full["nll_bits_per_tok"] <= 1.75
        and full["rep3_pct"] < 2.5
    )
    gate2_verdict = "GO" if (veto_go or full_go) else "NO-GO"

    summary = {
        "gate": "Gate 2 — Open-Slot Entity Blackboard + Frozen 5.12 MiB HD-TM v8 (100 Val Stories)",
        "verdict": gate2_verdict,
        "verdict_detail": {
            "veto_only_go": veto_go,
            "full_go": full_go,
            "p3_any_drift_pct": p3["any_drift_pct"],
            "veto_any_drift_pct": veto["any_drift_pct"],
            "full_any_drift_pct": full["any_drift_pct"],
            "veto_nll": veto["nll_bits_per_tok"],
            "full_nll": full["nll_bits_per_tok"],
            "veto_rep3_pct": veto["rep3_pct"],
            "full_rep3_pct": full["rep3_pct"],
        },
        "fp_verification": fp_info,
        "determinism_verified": det_ok,
        "wall_seconds": wall_s,
        **parsed,
    }
    with open(OUT, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n[4/4] Archived {OUT} — GATE 2 VERDICT: {gate2_verdict}")
    print("\n=== GATE 2 SUMMARY TABLE (100 HELD-OUT TINYSTORIES VAL STORIES, SOLO CORE) ===")
    hdr = f"{'Arm':27s} | {'NLL':>6s} | {'Rep3%':>5s} | {'Dist3%':>6s} | {'Ungr%':>5s} | {'Rst%':>5s} | {'PClsh%':>6s} | {'Drift%':>6s} | {'KeepAny':>7s} | {'KeepNam':>7s} | {'PCons%':>6s} | {'tok/s':>6s}"
    print(hdr)
    print("-" * len(hdr))
    for a in parsed["arms"]:
        print(f"{a['arm']:27s} | {a['nll_bits_per_tok']:6.3f} | {a['rep3_pct']:5.2f} | {a['dist3_pct']:6.2f} | "
              f"{a['ungr_pct']:5.1f} | {a['restart_pct']:5.1f} | {a['pclash_pct']:6.1f} | {a['any_drift_pct']:6.1f} | "
              f"{a['keep_any_pct']:7.1f} | {a['keep_named_pct']:7.1f} | {a['pcons_pct']:6.1f} | {a['tok_per_s']:6.1f}")

    print("\n=== DECODED SIDE-BY-SIDE ENGLISH SAMPLES (STORIES 0..5) ===")
    by_s = {}
    for s in parsed["samples"]:
        by_s.setdefault(s["story_idx"], []).append(s)
    for si in sorted(by_s):
        print(f"\n[Story {si}] PROMPT: {by_s[si][0]['prompt_text']}")
        for s in by_s[si]:
            fl = s["flags"]
            print(f"  {s['arm']:26s} (drift={fl['drift']} ungr={fl['ungr']} rst={fl['rst']} pcls={fl['pcls']} knam={fl['knam']} kany={fl['kany']}): {s['gen_text']}")


if __name__ == "__main__":
    main()
