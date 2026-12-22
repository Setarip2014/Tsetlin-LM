#!/usr/bin/env python3
"""
Gate 0 — Mandatory Verification Suite for HD-TM v2.
Checks:
  1. FP=0 strict grep on hd_tm_v2.c and hd_luts.h + objdump FP instruction check.
  2. Exact footprint = 293,888 B (287.00 KiB <= 298 KiB) across all ctx_modes & D.
  3. Untrained CE sanity check: Val-100K BPB in [2.879, 3.50].
  4. Bit-exact determinism across two 50K-token runs (LOSS_Q32 & WEIGHT_HASH).
  5. 1-core decode latency (<= 15.0 us/tok) across lag0, 2lag, 2lag_slow, 3lag at D=4096 (k=10).
"""

from __future__ import annotations

import json
import re
import subprocess

from run_v2 import BIN_V2, HD_DIR, META_JSON, run_hd_tm_v2


def main() -> None:
    meta = json.loads(META_JSON.read_text(encoding="utf-8"))
    val_bytes = str(meta["val_bytes"])
    report: dict = {}

    # 1. FP=0 grep + objdump check
    pat = re.compile(r"float|double|exp|log|tanh|sqrt", re.IGNORECASE)
    for fn in ("hd_tm_v2.c", "hd_luts.h"):
        hits = [f"{fn}:{i}: {l}" for i, l in enumerate((HD_DIR / fn).read_text().splitlines(), 1) if pat.search(l)]
        assert not hits, "FP=0 GREP FAILED:\n" + "\n".join(hits[:10])
    dis = subprocess.run(["objdump", "-d", str(BIN_V2)], capture_output=True, text=True, check=True).stdout
    fp_ins = re.findall(r"\b(?:v?(?:add|sub|mul|div|sqrt)(?:ss|sd|ps|pd)|cvtsi2s[sd])\b", dis)
    assert not fp_ins, f"FP CPU instructions found: {fp_ins[:10]}"
    print("[v2 Gate 0.1 PASS] FP=0 strict grep (0 matches) + objdump (0 FP instructions)")
    report["fp0_check"] = "PASS"

    # 2. Exact footprint (293,888 B = 287.00 KiB) & Untrained CE Sanity across all 4 ctx_modes
    for mode in ("lag0", "2lag", "2lag_slow", "3lag"):
        rec, _ = run_hd_tm_v2(
            ["--arm", f"v2_g0_untrained_{mode}", "--ctx-mode", mode, "--dim", "4096",
             "--eval-untrained", "--val-bytes", val_bytes],
            pin_core=0,
        )
        assert rec["model_bytes"] == 293888, f"Footprint mismatch on {mode}: {rec['model_bytes']}"
        assert rec["kib"] == 287.0 and rec["kib"] <= 298.0
        assert 2.879 <= rec["val_bpb"] <= 3.50, f"Untrained CE fail on {mode}: {rec['val_bpb']}"
        print(f"  [CE/Size OK] {mode}: {rec['model_bytes']} B ({rec['kib']:.2f} KiB), untrained BPB={rec['val_bpb']:.4f}")
    report["model_bytes"] = 293888
    report["untrained_bpb"] = rec["val_bpb"]

    # 3. Bit-exact determinism across two 50K-token runs (2lag_slow at D=4096 exercises all banks + slow ring!)
    det_args = [
        "--arm", "v2_g0_det", "--ctx-mode", "2lag_slow", "--dim", "4096",
        "--train-tokens", "50000", "--epochs", "1", "--seed", "1337", "--val-bytes", val_bytes,
    ]
    r1, _ = run_hd_tm_v2(det_args, pin_core=0)
    r2, _ = run_hd_tm_v2(det_args, pin_core=0)
    assert r1["loss_q32"] == r2["loss_q32"] and r1["weight_hash"] == r2["weight_hash"]
    print(
        f"[v2 Gate 0.3 PASS] Determinism (2lag_slow D=4096 50K): LOSS_Q32={r1['loss_q32']} "
        f"(Val BPB={r1['val_bpb']:.4f}), HASH={r1['weight_hash']} (train={r1['train_ms']}ms)"
    )
    report["determinism"] = {
        "status": "PASS",
        "loss_q32": r1["loss_q32"],
        "val_bpb": r1["val_bpb"],
        "weight_hash": r1["weight_hash"],
        "train_ms_50k": r1["train_ms"],
    }

    # 4. 1-core decode latency across all 4 ctx_modes at D=4096 (realistic k=10 active literals/clause)
    speeds = {}
    for mode in ("lag0", "2lag", "2lag_slow", "3lag"):
        rec, _ = run_hd_tm_v2(
            ["--arm", f"v2_g0_spd_{mode}", "--ctx-mode", mode, "--dim", "4096",
             "--eval-untrained", "--bench-decode-k", "10", "--val-bytes", val_bytes],
            pin_core=0,
        )
        speeds[mode] = rec["us_per_tok"]
        print(
            f"[v2 Gate 0.4] 1c decode {mode:9s} D=4096 (k=10, Fire={rec['fire_pct']:.2f}%): "
            f"{rec['us_per_tok']:.2f} us/tok (target <= 15.0)"
        )
        assert rec["us_per_tok"] <= 15.0, f"Decode exceeded 15 us/tok on {mode}: {rec['us_per_tok']}"
    report["decode_us_per_tok"] = speeds

    out = HD_DIR / "results_v2_gate0.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[v2 Gate 0 PASS] Saved -> {out}")


if __name__ == "__main__":
    main()
