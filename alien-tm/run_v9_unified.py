#!/usr/bin/env python3
"""
run_v9_unified.py — Gate 2 Apples-to-Apples 100-Story Entity Reuse Showdown:
Blackboard-Native HD-TM v9 vs Frozen HD-TM v8 (results_gate2_unified.json).
"""

import json
import os
import re
import subprocess
import sys
import time
import sentencepiece as spm

BASE = os.path.dirname(os.path.abspath(__file__))
BIN  = os.path.join(BASE, "alien_unified_v9")
SRC  = os.path.join(BASE, "alien_unified_v9.c")
HDR1 = os.path.join(BASE, "bpe512_morph.h")
HDR2 = os.path.join(BASE, "..", "hd-tm", "stream_bb512.h")
SPM  = os.path.join(BASE, "..", "hd-tm", "data", "spm_bpe512.model")
OUT  = os.path.join(BASE, "results_v9_unified.json")
V8_RES = os.path.join(BASE, "results_gate2_unified.json")

FP_SRC_RE = re.compile(r"\b(?:float|double|exp|log|tanh|sqrt)\b", re.I)
FP_ASM_RE = re.compile(
    r"^(v?(add|sub|mul|div|sqrt|fmadd|fmsub|fnmadd|fnmsub|max|min|comi|ucomi|cvt\w*)(ss|sd|ps|pd)|"
    r"f(ld|st|stp|add|sub|mul|div|com|comp|chs|abs|sqrt|sin|cos|yl2x).*)$"
)


def compile_and_check_fp():
    cmd = ["gcc", "-std=c99", "-O3", "-march=native", "-I../hd-tm",
           "-Wall", "-Wextra", "-Werror", "-o", BIN, SRC]
    subprocess.run(cmd, cwd=BASE, check=True)

    src_hits = {}
    for fn in [SRC, HDR1, HDR2]:
        hits = FP_SRC_RE.findall(open(fn).read())
        src_hits[os.path.basename(fn)] = len(hits)
        assert len(hits) == 0, f"FP violation in {fn}: {hits[:5]}"

    asm = subprocess.check_output(["objdump", "-d", BIN], text=True)
    fp_insns = []
    for ln in asm.splitlines():
        parts = ln.split("\t")
        if len(parts) >= 3:
            mnem = parts[2].strip().split()[0]
            if FP_ASM_RE.match(mnem):
                fp_insns.append(ln.strip())
    assert len(fp_insns) == 0, f"FP CPU insns found: {fp_insns[:5]}"
    return {"source_hits": src_hits, "asm_fp_insns": len(fp_insns), "passed": True}


def parse_output(text, sp):
    res = {"meta": {}, "gate0": {}, "critics": {}, "arms": [], "samples": []}
    for ln in text.splitlines():
        if ln.startswith("V9_CKPT_BYTES="):
            res["meta"]["v9_ckpt_bytes"] = int(ln.split("=")[1])
        elif ln.startswith("V9_WEIGHT_HASH="):
            res["meta"]["v9_weight_hash"] = ln.split("=")[1]
        elif ln.startswith("STREAM_BB_BYTES="):
            res["meta"]["stream_bb_bytes"] = int(ln.split("=")[1])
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
        elif ln.startswith("VAL_STORIES="):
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
                meta_d = {kv.split("=")[0]: int(kv.split("=")[1]) for kv in m.group(3).split()}
                res["samples"].append({
                    "story_idx": int(m.group(1)),
                    "arm": m.group(2),
                    "flags": meta_d,
                    "prompt_text": sp.decode(p_ids),
                    "gen_text": sp.decode(g_ids),
                })
    return res


def main():
    ckpt = sys.argv[1] if len(sys.argv) > 1 else "../hd-tm/ckpt_v9_bb_full_s2_ep4.bin"
    res_json = sys.argv[2] if len(sys.argv) > 2 else "../hd-tm/results_v9_full_bb_full_s2.json"
    bb_vote = sys.argv[3] if len(sys.argv) > 3 else "1"

    sp = spm.SentencePieceProcessor(model_file=SPM)
    print("[1/4] Compiling alien_unified_v9.c and auditing FP=0...")
    fp_info = compile_and_check_fp()
    print("  FP=0 PASS:", fp_info)

    exp_args = []
    if os.path.exists(os.path.join(BASE, res_json)):
        v9r = json.loads(open(os.path.join(BASE, res_json)).read())
        exp_args = ["--expected-loss", str(v9r["loss_q32"]), "--expected-hash", v9r["weight_hash"]]
        print(f"  Loaded Gate-0 reference: loss_q32={v9r['loss_q32']} hash={v9r['weight_hash']} val_bpb={v9r['val_bpb']}")

    print(f"[2/4] Running 100-story solo-core (taskset -c 0) Unified Eval on {ckpt}...")
    t0 = time.time()
    out_main = subprocess.check_output(
        ["taskset", "-c", "0", BIN, "--ckpt", ckpt, "--bb-native", "1", "--bb-vote", bb_vote,
         "--n-stories", "100", "--seed", "42", "--skip-gate0", "0", "--print-toks", "1"] + exp_args,
        cwd=BASE, text=True,
    )
    wall_s = round(time.time() - t0, 1)
    parsed = parse_output(out_main, sp)
    print(f"  Completed 100 stories in {wall_s}s!")

    print("[3/4] Verifying bit-exact determinism (20-story repeat run)...")
    d1 = parse_output(subprocess.check_output(
        ["taskset", "-c", "0", BIN, "--ckpt", ckpt, "--bb-native", "1", "--bb-vote", bb_vote,
         "--n-stories", "20", "--seed", "42", "--skip-gate0", "1", "--print-toks", "0"],
        cwd=BASE, text=True), sp)
    d2 = parse_output(subprocess.check_output(
        ["taskset", "-c", "0", BIN, "--ckpt", ckpt, "--bb-native", "1", "--bb-vote", bb_vote,
         "--n-stories", "20", "--seed", "42", "--skip-gate0", "1", "--print-toks", "0"],
        cwd=BASE, text=True), sp)
    det_ok = (d1["critics"]["critic_hash"] == d2["critics"]["critic_hash"] == parsed["critics"]["critic_hash"]
              and all(a["hash"] == b["hash"] for a, b in zip(d1["arms"], d2["arms"])))
    assert det_ok, "Determinism check failed!"
    print(f"  Determinism PASS={det_ok}")

    summary = {
        "ckpt": ckpt,
        "bb_vote": int(bb_vote),
        "fp_verification": fp_info,
        "determinism_verified": det_ok,
        "wall_seconds": wall_s,
        **parsed,
    }
    with open(OUT, "w") as f:
        json.dump(summary, f, indent=2)

    v8_arms = {}
    if os.path.exists(V8_RES):
        v8_arms = {a["arm"]: a for a in json.loads(open(V8_RES).read())["arms"]}

    print(f"\n[4/4] Archived {OUT}")
    print("\n=== 100-STORY HELD-OUT ENTITY REUSE COMPARISON: HD-TM v9 (BLACKBOARD-NATIVE) vs HD-TM v8 ===")
    hdr = f"{'Arm':27s} | {'NLL':>6s} | {'Rep3%':>5s} | {'Ungr%':>5s} | {'PClsh%':>6s} | {'Drift%':>6s} | {'KeepAny':>7s} | {'KeepNam':>7s} | {'ΔKeepN':>7s} | {'PCons%':>6s} | {'tok/s':>6s}"
    print(hdr)
    print("-" * len(hdr))
    for a in parsed["arms"]:
        v8a = v8_arms.get(a["arm"])
        dkn = f"{a['keep_named_pct'] - v8a['keep_named_pct']:+6.1f}%" if v8a else "   n/a "
        print(f"{a['arm']:27s} | {a['nll_bits_per_tok']:6.3f} | {a['rep3_pct']:5.2f} | "
              f"{a['ungr_pct']:5.1f} | {a['pclash_pct']:6.1f} | {a['any_drift_pct']:6.1f} | "
              f"{a['keep_any_pct']:7.1f} | {a['keep_named_pct']:7.1f} | {dkn:>7s} | {a['pcons_pct']:6.1f} | {a['tok_per_s']:6.1f}")


if __name__ == "__main__":
    main()
