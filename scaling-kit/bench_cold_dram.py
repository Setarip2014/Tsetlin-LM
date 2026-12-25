#!/usr/bin/env python3
"""
bench_cold_dram.py — Strictly Sequential Idle 1-Core Cold-DRAM Autoregressive Decode Benchmark
                     comparing unified_tm_scale (0-FP) vs Modern Causal Transformer (FP32 & BF16)
                     across 14 MiB / 64 MiB / 256 MiB and W = 512 / 2048 / 4096.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path

from train_transformer_scale import make_preset


def run_cmd(cmd: list[str]) -> str:
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=True)
    return p.stdout


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--V", type=int, default=16384, choices=[8192, 16384, 32768])
    ap.add_argument("--cb", default="data/v16384/cb_120m_m1024.bin")
    ap.add_argument("--vocab", default="data/v16384/vocab.txt")
    ap.add_argument("--counts", default="data/v16384/counts.u32")
    ap.add_argument("--val", default="data/v16384/lm_val.u16")
    ap.add_argument("--tiers", default="14m,64m,256m")
    ap.add_argument("--ws", default="512,2048,4096")
    ap.add_argument("--tm-steps", type=int, default=1000)
    ap.add_argument("--out", default="results_cold_dram_latency.json")
    args = ap.parse_args()

    tiers = [x.strip() for x in args.tiers.split(",") if x.strip()]
    ws = [int(x.strip()) for x in args.ws.split(",") if x.strip()]
    rows = []

    print(f"{'Tier':6s} {'W':5s} | {'TM (MiB)':8s} {'TM us/t':8s} | {'FP32 (MiB)':10s} {'FP32 us/t':10s} {'xFP32':7s} | {'BF16 (MiB)':10s} {'BF16 us/t':10s} {'xBF16':7s}", flush=True)
    print("-" * 105, flush=True)

    for tier in tiers:
        tmp_js = Path(f"/tmp/tm_dec_{tier}.json")
        cmd_tm = [
            "./unified_tm_scale", "--tier", tier, "--cb", args.cb,
            "--vocab", args.vocab, "--counts", args.counts, "--val", args.val,
            "--bench-decode", str(args.tm_steps), "--eval-W", ",".join(str(w) for w in ws),
            "--json", str(tmp_js),
        ]
        run_cmd(cmd_tm)
        tm_data = json.loads(tmp_js.read_text())
        tm_mib = tm_data["model_bytes"] / 1048576.0

        p_fp = make_preset(tier, "fp32", args.V)
        p_bf = make_preset(tier, "bf16", args.V)
        n_tf = 80 if tier == "14m" else (24 if tier == "64m" else 10)

        for W in ws:
            tm_us = tm_data["decode_ns_per_tok"][f"W{W}"] / 1000.0

            out_fp = run_cmd([
                "./bench_tf_decode_scale", "--V", str(args.V),
                "--d", str(p_fp["d"]), "--L", str(p_fp["L"]), "--H", str(p_fp["H"]), "--ff", str(p_fp["ff"]),
                "--W", str(W), "--N", str(n_tf), "--bf16", "0",
            ])
            fp_us = float(json.loads(out_fp.strip().splitlines()[-1])["us_per_tok"])

            out_bf = run_cmd([
                "./bench_tf_decode_scale", "--V", str(args.V),
                "--d", str(p_bf["d"]), "--L", str(p_bf["L"]), "--H", str(p_bf["H"]), "--ff", str(p_bf["ff"]),
                "--W", str(W), "--N", str(n_tf), "--bf16", "1",
            ])
            bf_us = float(json.loads(out_bf.strip().splitlines()[-1])["us_per_tok"])

            row = {
                "tier": tier, "V": args.V, "W": W,
                "tm_mib": round(tm_mib, 2), "tm_us": round(tm_us, 2),
                "tf_fp32_mib": p_fp["model_mib"], "tf_fp32_us": round(fp_us, 2),
                "speedup_vs_fp32": round(fp_us / max(0.01, tm_us), 2),
                "tf_bf16_mib": p_bf["model_mib"], "tf_bf16_us": round(bf_us, 2),
                "speedup_vs_bf16": round(bf_us / max(0.01, tm_us), 2),
            }
            rows.append(row)
            print(f"{tier:6s} {W:5d} | {tm_mib:8.2f} {tm_us:8.2f} | "
                  f"{p_fp['model_mib']:10.2f} {fp_us:10.1f} {row['speedup_vs_fp32']:6.1f}x | "
                  f"{p_bf['model_mib']:10.2f} {bf_us:10.1f} {row['speedup_vs_bf16']:6.1f}x", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rows, indent=2))
    print(f"Saved -> {args.out}")


if __name__ == "__main__":
    main()
