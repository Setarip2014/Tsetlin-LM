#!/usr/bin/env python3
"""
Pillar 3 Verification & Benchmark Suite for alien_ts_search.c:
  1. Compiles alien_ts_search.c (-std=c99 -O3 -march=native -I../hd-tm -Wall -Wextra -Werror)
  2. Verifies strict FP=0 across alien_ts_search.c, ../hd-tm/hd_tm_v8.c, ../hd-tm/hd_luts.h,
     and objdump -d alien_ts_search (0 FP CPU instructions!)
  3. Runs Gate 0 bit-exact checkpoint verification + full 50-story Bench 3A & 40-story Bench 3B
  4. Verifies bit-exact determinism across a second run on 10 stories (exact SV_HASH & token streams)
  5. Decodes real TinyStories English samples via SentencePiece and saves results_p3_summary.json.
"""
import json
import os
import re
import subprocess
import sentencepiece as spm

DIR = os.path.dirname(os.path.abspath(__file__))
HD_DIR = os.path.normpath(os.path.join(DIR, "..", "hd-tm"))
SRC = os.path.join(DIR, "alien_ts_search.c")
BIN = os.path.join(DIR, "alien_ts_search")
SPM_MODEL = os.path.join(HD_DIR, "data", "spm_bpe512.model")
OUT_JSON = os.path.join(DIR, "results_p3_summary.json")

FP_SRC_RE = re.compile(r"\b(?:float|double|exp|log|tanh|sqrt)\b", re.IGNORECASE)
FP_ASM_RE = re.compile(
    r"\t(?:v?(?:add|sub|mul|div|sqrt|cvt|comi|ucomi|rcp|rsqrt|fmadd|fmsub|max|min)[sp][sd]"
    r"|f(?:add|sub|mul|div|ld|st|stp|com|comp|chs|abs|sqrt|sin|cos))"
)


def compile_and_verify_fp0():
    subprocess.check_call(
        ["gcc", "-std=c99", "-O3", "-march=native", f"-I{HD_DIR}", "-Wall", "-Wextra", "-Werror", "-o", BIN, SRC]
    )
    src_files = [
        SRC,
        os.path.join(HD_DIR, "hd_tm_v8.c"),
        os.path.join(HD_DIR, "hd_luts.h"),
    ]
    src_hits = {}
    for p in src_files:
        hits = FP_SRC_RE.findall(open(p, "r", encoding="utf-8").read())
        src_hits[os.path.basename(p)] = len(hits)
        assert len(hits) == 0, f"FP regex hit in {p}: {hits[:5]}"
    asm = subprocess.check_output(["objdump", "-d", BIN], text=True)
    asm_hits = [l.strip() for l in asm.splitlines() if FP_ASM_RE.search(l)]
    assert len(asm_hits) == 0, f"FP asm instructions found: {asm_hits[:5]}"
    return {"fp_src_hits": src_hits, "fp_asm_hits": len(asm_hits)}


def strip_timing(text):
    out = []
    for l in text.splitlines():
        l = re.sub(r"SV_TRAIN_MS=\d+", "SV_TRAIN_MS=X", l)
        l = re.sub(r"GATE0_US_X100=\d+", "GATE0_US_X100=X", l)
        l = re.sub(r"US_TOK=\d+ MS_STORY_X10=\d+", "US_TOK=X MS_STORY_X10=X", l)
        out.append(l)
    return "\n".join(out)


def parse_and_decode(text, sp):
    res = {
        "gate0": {},
        "story_veto": {},
        "hard_veto": {},
        "story_veto_rules": [],
        "hard_veto_rules": [],
        "bench3a_open": [],
        "bench3b_steer": [],
        "samples_open": [],
        "samples_steer": [],
    }
    rule_mode = None
    for line in text.splitlines():
        if line.startswith("V8_CKPT_BYTES="):
            res["gate0"]["v8_ckpt_bytes"] = int(line.split("=")[1])
        elif line.startswith("V8_WEIGHT_HASH="):
            res["gate0"]["v8_weight_hash"] = line.split("=")[1].strip()
        elif line.startswith("CTX_SNAP_BYTES="):
            res["gate0"]["ctx_snap_bytes"] = int(line.split("=")[1])
        elif line.startswith("GATE0_VAL_LOSS_Q32="):
            m = re.match(r"GATE0_VAL_LOSS_Q32=(\d+) GATE0_L1_LOSS_Q32=(\d+) GATE0_US_X100=(\d+)", line)
            if m:
                loss_q32 = int(m.group(1))
                l1_q32 = int(m.group(2))
                res["gate0"]["val_loss_q32"] = loss_q32
                res["gate0"]["l1_loss_q32"] = l1_q32
                res["gate0"]["val_bpb"] = round(loss_q32 / ((1 << 32) * 276519.0), 6)
                res["gate0"]["l1_bpb"] = round(l1_q32 / ((1 << 32) * 276519.0), 6)
                res["gate0"]["us_per_tok"] = int(m.group(3)) / 100.0
        elif line.startswith("GATE0_STEP_MATCH="):
            res["gate0"]["step_match_bit_exact"] = ("GATE0_STEP_MATCH=1" in line)
        elif line.startswith("STORY_VETO_BYTES="):
            m = re.match(r"STORY_VETO_BYTES=(\d+) HARD_VETO_BYTES=(\d+) SV_TRAIN_MS=(\d+) SV_HASH=(0x[0-9a-fA-F]+)", line)
            if m:
                res["story_veto"]["bytes"] = int(m.group(1))
                res["hard_veto"]["bytes"] = int(m.group(2))
                res["story_veto"]["train_ms"] = int(m.group(3))
                res["story_veto"]["weight_hash"] = m.group(4)
        elif line.startswith("STORY_VETO_VAL ") or line.startswith("HARD_VETO_VAL "):
            is_hard = line.startswith("HARD_VETO_VAL ")
            m = re.match(
                r"(?:STORY|HARD)_VETO_VAL N_TR=(\d+) N_VA=(\d+) BAL_BP=(\d+) TPR_BP=(\d+) TNR_BP=(\d+) \| "
                r"DET_LOOP_BP=(\d+) DET_STUT_BP=(\d+) DET_SPLICE_BP=(\d+) DET_PUNCT_BP=(\d+)",
                line,
            )
            if m:
                tgt = res["hard_veto"] if is_hard else res["story_veto"]
                tgt.update(
                    {
                        "n_tr": int(m.group(1)),
                        "n_va": int(m.group(2)),
                        "bal_pct": int(m.group(3)) / 100.0,
                        "tpr_pct": int(m.group(4)) / 100.0,
                        "tnr_pct": int(m.group(5)) / 100.0,
                        "det_loop_pct": int(m.group(6)) / 100.0,
                        "det_stutter_pct": int(m.group(7)) / 100.0,
                        "det_splice_pct": int(m.group(8)) / 100.0,
                        "det_punct_pct": int(m.group(9)) / 100.0,
                    }
                )
        elif line.startswith("--- DECOMPILED STORY-VETO"):
            rule_mode = "soft"
        elif line.startswith("--- DECOMPILED ASYMMETRIC HARD-VETO"):
            rule_mode = "hard"
        elif rule_mode and line.startswith("  ["):
            if rule_mode == "soft":
                res["story_veto_rules"].append(line)
            else:
                res["hard_veto_rules"].append(line)
        elif line.startswith("BENCH3A["):
            rule_mode = None
            m = re.match(
                r"BENCH3A\[([^\]]+)\] NLL_MB=(\d+) REP3_BP=(\d+) REP4_BP=(\d+) DIST2_BP=(\d+) "
                r"DIST3_BP=(\d+) VETO_PASS_BP=(\d+) ENT_KEEP_BP=(\d+) US_TOK=(\d+) MS_STORY_X10=(\d+)",
                line,
            )
            if m:
                res["bench3a_open"].append(
                    {
                        "arm": m.group(1),
                        "nll_bits_per_tok": int(m.group(2)) / 1000.0,
                        "rep3_pct": int(m.group(3)) / 100.0,
                        "rep4_pct": int(m.group(4)) / 100.0,
                        "dist2_pct": int(m.group(5)) / 100.0,
                        "dist3_pct": int(m.group(6)) / 100.0,
                        "veto_pass_pct": int(m.group(7)) / 100.0,
                        "ent_keep_pct": int(m.group(8)) / 100.0,
                        "us_per_tok": int(m.group(9)),
                        "ms_per_story": int(m.group(10)) / 10.0,
                    }
                )
        elif line.startswith("BENCH3B["):
            rule_mode = None
            m = re.match(
                r"BENCH3B\[([^\]]+)\] HIT_BP=(\d+) JOINT_CLEAN_BP=(\d+) NLL_MB=(\d+) "
                r"REP3_BP=(\d+) VETO_PASS_BP=(\d+) US_TOK=(\d+) MS_STORY_X10=(\d+)",
                line,
            )
            if m:
                res["bench3b_steer"].append(
                    {
                        "arm": m.group(1),
                        "hit_pct": int(m.group(2)) / 100.0,
                        "joint_clean_pct": int(m.group(3)) / 100.0,
                        "nll_bits_per_tok": int(m.group(4)) / 1000.0,
                        "rep3_pct": int(m.group(5)) / 100.0,
                        "veto_pass_pct": int(m.group(6)) / 100.0,
                        "us_per_tok": int(m.group(7)),
                        "ms_per_story": int(m.group(8)) / 10.0,
                    }
                )
        elif line.startswith("SAMPLE_OPEN["):
            rule_mode = None
            m = re.match(r"^SAMPLE_OPEN\[p=(\d+) arm=([^\]]+)\] PROMPT: ([^|]+) \| GEN: (.+)$", line)
            if m:
                pt = [int(x) for x in m.group(3).split()]
                gt = [int(x) for x in m.group(4).split()]
                res["samples_open"].append(
                    {
                        "prompt_idx": int(m.group(1)),
                        "arm": m.group(2),
                        "prompt_text": sp.decode(pt),
                        "gen_text": sp.decode(gt),
                    }
                )
        elif line.startswith("SAMPLE_STEER["):
            rule_mode = None
            m = re.match(r"^SAMPLE_STEER\[p=(\d+) tgt=(\d+) hit=(\d+) arm=([^\]]+)\] PROMPT: ([^|]+) \| GEN: (.+)$", line)
            if m:
                pt = [int(x) for x in m.group(5).split()]
                gt = [int(x) for x in m.group(6).split()]
                tid = int(m.group(2))
                res["samples_steer"].append(
                    {
                        "prompt_idx": int(m.group(1)),
                        "target_id": tid,
                        "target_piece": sp.id_to_piece(tid),
                        "hit": int(m.group(3)) == 1,
                        "arm": m.group(4),
                        "prompt_text": sp.decode(pt),
                        "gen_text": sp.decode(gt),
                    }
                )
    return res


def main():
    fp = compile_and_verify_fp0()
    print(f"FP=0 VERIFIED: {fp}")
    sp = spm.SentencePieceProcessor(model_file=SPM_MODEL)

    # 1. Bit-exact determinism check (2 runs on 6 stories, skipping full 100K val sweep)
    det_a = subprocess.check_output(
        [BIN, "--seed", "42", "--skip-gate0", "1", "--n-open", "6", "--n-steer", "6", "--print-toks", "1"],
        text=True,
    )
    det_b = subprocess.check_output(
        [BIN, "--seed", "42", "--skip-gate0", "1", "--n-open", "6", "--n-steer", "6", "--print-toks", "1"],
        text=True,
    )
    assert strip_timing(det_a) == strip_timing(det_b), "PILLAR 3 DETERMINISM MISMATCH!"
    print("DETERMINISM VERIFIED: bit-exact identical VetoTM hashes, metrics, and generated tokens!")

    # 2. Full Pillar 3 benchmark: Gate 0 (100K val) + 50 Open Val Stories + 40 Constrained Steer Val Stories
    full_out = subprocess.check_output(
        [BIN, "--seed", "42", "--skip-gate0", "0", "--n-open", "50", "--n-steer", "40", "--print-toks", "1"],
        text=True,
    )
    parsed = parse_and_decode(full_out, sp)
    summary = {
        "fp_verification": fp,
        "determinism_verified": True,
        "n_open_stories": 50,
        "n_steer_stories": 40,
        **parsed,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved {OUT_JSON}\n")

    print("=== GATE 0, SOFT STORY-VETO & ASYMMETRIC HARD-VETO ===")
    print("GATE0:", json.dumps(summary["gate0"], indent=2))
    print("SOFT_VETO (2.0 KiB):", json.dumps(summary["story_veto"], indent=2))
    print("HARD_VETO (1.0 KiB):", json.dumps(summary["hard_veto"], indent=2))
    print("\n=== DECOMPILED ASYMMETRIC HARD-VETO RULES (1.0 KiB, ZERO-OVERRIDE) ===")
    for r in summary["hard_veto_rules"]:
        print(r)

    print("\n=== BENCH 3A: OPEN-ENDED TINYSTORIES (50 HELD-OUT VAL STORIES, 48 TOKS) ===")
    for row in summary["bench3a_open"]:
        print(
            f"  {row['arm']:30s} | NLL={row['nll_bits_per_tok']:.3f}b | Rep3={row['rep3_pct']:5.2f}% "
            f"Rep4={row['rep4_pct']:5.2f}% | Dist2={row['dist2_pct']:5.2f}% | VetoPass={row['veto_pass_pct']:6.2f}% | "
            f"EntKeep={row['ent_keep_pct']:5.2f}% | {row['ms_per_story']:5.1f} ms/story ({row['us_per_tok']} us/tok)"
        )

    print("\n=== BENCH 3B: HARD CONSTRAINED STEERING (40 HELD-OUT VAL STORIES, 48 TOKS) ===")
    for row in summary["bench3b_steer"]:
        print(
            f"  {row['arm']:30s} | Hit={row['hit_pct']:6.2f}% | CleanJoint={row['joint_clean_pct']:6.2f}% | "
            f"NLL={row['nll_bits_per_tok']:.3f}b | Rep3={row['rep3_pct']:5.2f}% | VetoPass={row['veto_pass_pct']:6.2f}% | "
            f"{row['ms_per_story']:5.1f} ms/story ({row['us_per_tok']} us/tok)"
        )

    print("\n=== DECODED SIDE-BY-SIDE ENGLISH SAMPLES (OPEN) ===")
    for s in summary["samples_open"]:
        if s["prompt_idx"] < 3:
            print(f"[p={s['prompt_idx']} {s['arm']}]")
            print(f"  PROMPT: {s['prompt_text']}")
            print(f"  GEN   : {s['gen_text']}")

    print("\n=== DECODED SIDE-BY-SIDE ENGLISH SAMPLES (STEERED) ===")
    for s in summary["samples_steer"]:
        if s["prompt_idx"] < 3:
            print(f"[p={s['prompt_idx']} target={s['target_piece']!r} hit={s['hit']} {s['arm']}]")
            print(f"  PROMPT: {s['prompt_text']}")
            print(f"  GEN   : {s['gen_text']}")


if __name__ == "__main__":
    main()
