#!/usr/bin/env python3
"""
Gate 0 — Mandatory Verification & Cross-Entropy Sanity Suite for HD-TM v0.
Checks:
  1. Strict FP=0 grep check on hd_tm.c and hd_luts.h (zero float/double/exp/log/tanh/sqrt).
  2. Strict footprint parity across D in {256, 1024, 2048, 4096} (exact 163,584 B <= 298 KiB).
  3. Cross-Entropy Sanity Check: untrained model on Val-100K MUST satisfy
     2.879 <= Val BPB <= 3.50 (strictly >= unigram floor, proving no max(q, 4096-q) bug).
  4. Bit-Exact Determinism: two identical seeded runs produce identical LOSS_Q32 & WEIGHT_HASH.
  5. 1-core decode latency (us/tok) for D=256 and D=4096 (with realistic k=6 active literals/clause).
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

from run_arm import HD_DIR, META_JSON, run_hd_tm


def main() -> None:
    meta = json.loads(META_JSON.read_text(encoding="utf-8"))
    val_bytes = str(meta["val_bytes"])
    report: dict = {}

    # 1. FP=0 grep check (strict substring check on hd_tm.c & hd_luts.h)
    pat = re.compile(r"float|double|exp|log|tanh|sqrt", re.IGNORECASE)
    fp_hits = []
    for fname in ("hd_tm.c", "hd_luts.h"):
        for lineno, line in enumerate((HD_DIR / fname).read_text(encoding="utf-8").splitlines(), 1):
            if pat.search(line):
                fp_hits.append(f"{fname}:{lineno}: {line.strip()}")
    assert not fp_hits, f"FP=0 CHECK FAILED:\n" + "\n".join(fp_hits[:10])
    print("[Gate 0.1 PASS] FP=0 strict grep: 0 matches in hd_tm.c and hd_luts.h")
    report["fp0_check"] = "PASS"

    # 2. Cross-Entropy Sanity Check + Footprint Parity across all D
    untrained_results = {}
    for D in (256, 1024, 2048, 4096):
        rec, _ = run_hd_tm(
            ["--arm", f"gate0_untrained_D{D}", "--dim", str(D), "--eval-untrained", "--val-bytes", val_bytes],
            pin_core=0,
        )
        untrained_results[D] = rec
        assert rec["model_bytes"] == 163584, f"Footprint mismatch for D={D}: {rec['model_bytes']}"
        assert rec["kib"] <= 298.0
        assert 2.879 <= rec["val_bpb"] <= 3.50, (
            f"CROSS-ENTROPY SANITY FAILED for D={D}: untrained BPB={rec['val_bpb']:.4f} "
            f"outside [2.879, 3.50]!"
        )
    # Verify exact LOSS_Q32 identity across all D when untrained
    losses = {untrained_results[D]["loss_q32"] for D in (256, 1024, 2048, 4096)}
    assert len(losses) == 1, f"Untrained LOSS_Q32 differed across D: {losses}"
    print(
        f"[Gate 0.2 PASS] Cross-Entropy Sanity & Footprint Parity: "
        f"untrained Val-100K BPB={untrained_results[256]['val_bpb']:.4f} "
        f"(in [2.879, 3.50]), exact 163,584 B ({untrained_results[256]['kib']:.2f} KiB) across D=256..4096"
    )
    report["untrained_bpb"] = untrained_results[256]["val_bpb"]
    report["untrained_loss_q32"] = untrained_results[256]["loss_q32"]
    report["model_bytes"] = 163584

    # 3. Bit-Exact Determinism Check (two identical 50K-tok runs)
    det_args = [
        "--arm", "gate0_det", "--dim", "1024", "--tol", "1", "--decay-sh", "2",
        "--train-tokens", "50000", "--epochs", "1", "--seed", "1337", "--val-bytes", val_bytes,
    ]
    r1, _ = run_hd_tm(det_args, pin_core=0)
    r2, _ = run_hd_tm(det_args, pin_core=0)
    assert r1["loss_q32"] == r2["loss_q32"], f"Determinism LOSS_Q32 mismatch: {r1['loss_q32']} != {r2['loss_q32']}"
    assert r1["weight_hash"] == r2["weight_hash"], f"Determinism HASH mismatch: {r1['weight_hash']} != {r2['weight_hash']}"
    print(
        f"[Gate 0.3 PASS] Bit-Exact Determinism: "
        f"LOSS_Q32={r1['loss_q32']} (Val BPB={r1['val_bpb']:.4f}), "
        f"WEIGHT_HASH={r1['weight_hash']} (exact match across 2 runs)"
    )
    report["determinism"] = {
        "status": "PASS",
        "loss_q32": r1["loss_q32"],
        "val_bpb": r1["val_bpb"],
        "weight_hash": r1["weight_hash"],
        "fire_pct": r1["fire_pct"],
        "polar": r1["polar"],
        "avg_inc": r1["avg_inc"],
        "train_ms_50k": r1["train_ms"],
    }

    # 4. 1-core Decode Speed Benchmark (D=256 and D=4096, realistic k=6 literals/clause)
    speed = {}
    for D in (256, 4096):
        rec, _ = run_hd_tm(
            [
                "--arm", f"gate0_speed_D{D}", "--dim", str(D), "--tol", "1",
                "--eval-untrained", "--bench-decode-k", "6", "--val-bytes", val_bytes,
            ],
            pin_core=0,
        )
        speed[D] = rec["us_per_tok"]
        print(
            f"[Gate 0.4] 1-core decode D={D} (k=6): {rec['us_per_tok']:.2f} us/tok "
            f"(Fire={rec['fire_pct']:.1f}%, target <= 15.0 us/tok)"
        )
    assert speed[256] <= 15.0 and speed[4096] <= 15.0, f"Decode speed exceeded 15 us/tok: {speed}"
    print(f"[Gate 0.4 PASS] 1-core decode speed: D=256 -> {speed[256]:.2f} us/tok | D=4096 -> {speed[4096]:.2f} us/tok")
    report["decode_us_per_tok"] = speed

    out = HD_DIR / "results_gate0.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved Gate 0 report -> {out}")


if __name__ == "__main__":
    main()
