#!/usr/bin/env python3
"""
Gate 1: Cold-DRAM Speed & Scaling Gate (5.12 MiB -> 14.1 GiB / ~25B Params)
  1. Compiles bench_scale.c (-std=c99 -O3 -march=native -Wall -Wextra -Werror)
  2. Verifies strict FP=0 (0 source regex hits, 0 FP CPU instructions in objdump -d)
  3. Verifies bit-exact determinism (CHECKSUM identical on repeated runs)
  4. Benchmarks solo 1-core decode + M=16/32 rollout search (pinned via taskset -c 0) across:
       - 5 MiB (L3 baseline), 20 MiB (in-L3), 256 MiB (5.7x L3), 1.0 GiB (23x L3),
         8.0 GiB (~13.8B params), and 14.1 GiB (~24.3B params — exact 25B class!)
       - Standard 4 KiB pages (MADV_NOHUGEPAGE) vs 2 MiB Hugepages (MADV_HUGEPAGE)
       - Naive SoA vs Bucket-Contiguous AoS memory layout
       - Brutal Cold-Uniform (ZERO L3 bucket reuse) vs Realistic Zipf-1.05 routing
  5. Evaluates hard GO/NO-GO criterion (< 150 us/tok on 1 core at 14.1 GiB, M=16 > 30-50 tok/s)
     and writes results_gate1_scale.json.
"""
import json
import os
import re
import subprocess

DIR = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(DIR, "bench_scale.c")
BIN = os.path.join(DIR, "bench_scale")
OUT_JSON = os.path.join(DIR, "results_gate1_scale.json")

FP_SRC_RE = re.compile(r"\b(?:float|double|exp|log|tanh|sqrt)\b", re.IGNORECASE)
FP_ASM_RE = re.compile(
    r"\t(?:v?(?:add|sub|mul|div|sqrt|cvt|comi|ucomi|rcp|rsqrt|fmadd|fmsub|max|min)[sp][sd]"
    r"|f(?:add|sub|mul|div|ld|st|stp|com|comp|chs|abs|sqrt|sin|cos))"
)


def compile_and_verify():
    subprocess.check_call(
        ["gcc", "-std=c99", "-O3", "-march=native", "-Wall", "-Wextra", "-Werror", "-o", BIN, SRC]
    )
    hits = FP_SRC_RE.findall(open(SRC, "r", encoding="utf-8").read())
    asm = subprocess.check_output(["objdump", "-d", BIN], text=True)
    asm_hits = [l.strip() for l in asm.splitlines() if FP_ASM_RE.search(l)]
    assert len(hits) == 0, f"FP src hits: {hits}"
    assert len(asm_hits) == 0, f"FP asm hits: {asm_hits[:5]}"
    return {"fp_src_hits": len(hits), "fp_asm_hits": len(asm_hits)}


def run_cfg(mb, layout, huge, prefetch=1, steps=20000, roll_toks=40, seed=42):
    cmd = [
        "taskset", "-c", "0", BIN,
        "--mb", str(mb), "--layout", layout, "--huge", str(huge),
        "--prefetch", str(prefetch), "--steps", str(steps),
        "--roll-toks", str(roll_toks), "--seed", str(seed),
    ]
    out = subprocess.check_output(cmd, text=True).strip()
    kv = {}
    for tok in out.split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            kv[k] = v
    rec = {
        "target_mb": mb,
        "mib": int(kv["MIB_X100"]) / 100.0,
        "gib": round(int(kv["MIB_X100"]) / 102400.0, 3),
        "params_m": int(kv["PARAMS_M"]),
        "params_b": round(int(kv["PARAMS_M"]) / 1000.0, 2),
        "buckets": int(kv["BUCKETS"]),
        "layout": kv["LAYOUT"],
        "hugepages": int(kv["HUGE"]),
        "prefetch": int(kv["PREF"]),
        "init_ms": int(kv["INIT_MS"]),
        "rss_mib": round(int(kv["RSS_KB"]) / 1024.0, 1),
        "anon_huge_mib": round(int(kv["ANON_HUGE_KB"]) / 1024.0, 1),
        "swap_mib": round(int(kv["SWAP_KB"]) / 1024.0, 1),
        "fire_pct": int(kv["FIRE_BP"]) / 100.0,
        "pre4_pass_pct": int(kv["PRE4_BP"]) / 100.0,
        "unif_us_per_tok": int(kv["UNIF_US_X100"]) / 100.0,
        "zipf_us_per_tok": int(kv["ZIPF_US_X100"]) / 100.0,
        "m16_unif_us_per_tok": int(kv["M16_UNIF_US"]),
        "m16_unif_tok_s": int(kv["M16_UNIF_TPS10"]) / 10.0,
        "m16_zipf_us_per_tok": int(kv["M16_ZIPF_US"]),
        "m16_zipf_tok_s": int(kv["M16_ZIPF_TPS10"]) / 10.0,
        "m32_unif_us_per_tok": int(kv["M32_UNIF_US"]),
        "m32_unif_tok_s": int(kv["M32_UNIF_TPS10"]) / 10.0,
        "m32_zipf_us_per_tok": int(kv["M32_ZIPF_US"]),
        "m32_zipf_tok_s": int(kv["M32_ZIPF_TPS10"]) / 10.0,
        "checksum": kv["CHECKSUM"],
    }
    return rec


def main():
    fp = compile_and_verify()
    print(f"FP=0 VERIFIED: {fp}")

    # Determinism check
    d1 = run_cfg(20, "aos", 1, steps=5000, roll_toks=20)
    d2 = run_cfg(20, "aos", 1, steps=5000, roll_toks=20)
    assert d1["checksum"] == d2["checksum"], f"Determinism mismatch: {d1['checksum']} != {d2['checksum']}"
    print(f"DETERMINISM VERIFIED: CHECKSUM={d1['checksum']} (fire={d1['fire_pct']:.2f}%, pre4={d1['pre4_pass_pct']:.2f}%)")

    # Full scaling sweep (all solo-pinned on core 0, zero contention!)
    # Note: 14,438 MiB = 14.10 GiB (~25.0B params!); check 12,288 MiB (12.0 GiB) too for 0-swap safety margin
    configs = [
        # (mb, layout, huge, steps, roll_toks)
        (5,     "aos", 0, 20000, 40),
        (5,     "aos", 1, 20000, 40),
        (20,    "aos", 0, 20000, 40),
        (20,    "aos", 1, 20000, 40),
        (256,   "aos", 0, 20000, 40),
        (256,   "aos", 1, 20000, 40),
        (1024,  "soa", 0, 20000, 40),
        (1024,  "aos", 0, 20000, 40),
        (1024,  "aos", 1, 20000, 40),
        (8192,  "aos", 0, 20000, 40),
        (8192,  "aos", 1, 20000, 40),
        (14438, "soa", 0, 15000, 32),
        (14438, "aos", 0, 15000, 32),
        (14438, "aos", 1, 15000, 32),
    ]

    results = []
    print("\n=== GATE 1: COLD-DRAM SPEED & SCALING SWEEP (SOLO 1-CORE PINNED, 0 FP) ===")
    for mb, layout, huge, steps, rt in configs:
        r = run_cfg(mb, layout, huge, prefetch=1, steps=steps, roll_toks=rt)
        results.append(r)
        print(
            f"  {r['gib']:6.2f} GiB ({r['params_b']:5.2f}B) | {r['layout'].upper():3s} {'2M-THP' if huge else '4K-PG ':6s} | "
            f"RSS={r['rss_mib']:7.1f}M THP={r['anon_huge_mib']:7.1f}M Swap={r['swap_mib']:4.1f}M | "
            f"1c: ColdUnif={r['unif_us_per_tok']:6.2f}us Zipf={r['zipf_us_per_tok']:6.2f}us | "
            f"M16(U/Z)={r['m16_unif_tok_s']:5.1f}/{r['m16_zipf_tok_s']:5.1f} tok/s | "
            f"M32(U/Z)={r['m32_unif_tok_s']:5.1f}/{r['m32_zipf_tok_s']:5.1f} tok/s | fire={r['fire_pct']:.2f}%"
        )

    best_25b = [r for r in results if r["target_mb"] == 14438 and r["layout"] == "aos" and r["hugepages"] == 1][0]
    go_decode_unif = best_25b["unif_us_per_tok"] < 150.0
    go_decode_zipf = best_25b["zipf_us_per_tok"] < 150.0
    go_m16_unif = best_25b["m16_unif_tok_s"] >= 30.0
    go_m16_zipf = best_25b["m16_zipf_tok_s"] >= 50.0
    verdict = "GO" if (go_decode_unif and go_decode_zipf and go_m16_unif) else "NO-GO"

    summary = {
        "gate": "Gate 1: Cold-DRAM Speed & Scaling Gate",
        "fp_verification": fp,
        "determinism_verified": True,
        "determinism_checksum_20mb": d1["checksum"],
        "criterion": "14.1 GiB (25B params) < 150 us/tok on 1 core AND M=16 rollouts > 30-50 tok/s",
        "best_14_1_gib": best_25b,
        "verdict": verdict,
        "runs": results,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nGATE 1 VERDICT: {verdict} (14.1 GiB AoS+2M-THP: ColdUnif={best_25b['unif_us_per_tok']:.2f} us/tok, "
          f"Zipf={best_25b['zipf_us_per_tok']:.2f} us/tok, M16={best_25b['m16_unif_tok_s']:.1f}/{best_25b['m16_zipf_tok_s']:.1f} tok/s)")
    print(f"Saved {OUT_JSON}")


if __name__ == "__main__":
    main()
