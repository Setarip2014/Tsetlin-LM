#!/usr/bin/env python3
"""Gate 0 verification for HD-TM v1: FP=0, footprint <= 298 KiB, CE sanity, determinism, 1c speed."""

from __future__ import annotations

import json
import re
from pathlib import Path

from run_v1 import HD_DIR, META_JSON, run_hd_tm_v1


def main() -> None:
    meta = json.loads(META_JSON.read_text(encoding="utf-8"))
    val_bytes = str(meta["val_bytes"])

    # 1. FP=0 strict grep
    pat = re.compile(r"float|double|exp|log|tanh|sqrt", re.IGNORECASE)
    for fn in ("hd_tm_v1.c", "hd_luts.h"):
        hits = [f"{fn}:{i}: {l}" for i, l in enumerate((HD_DIR / fn).read_text().splitlines(), 1) if pat.search(l)]
        assert not hits, f"FP=0 FAILED:\n" + "\n".join(hits[:10])
    print("[v1 Gate 0.1 PASS] FP=0 strict grep: 0 matches in hd_tm_v1.c and hd_luts.h")

    # 2. Untrained CE sanity + <= 298 KiB footprint across all 3 weight formats & C=1536/2048
    configs = [
        ("v1_g0_1536_L16_tern2", 1536, 16, "tern2", 4096),
        ("v1_g0_1536_L24_hyst2", 1536, 24, "hyst2", 4096),
        ("v1_g0_2048_L16_trit5", 2048, 16, "trit5", 4096),
        ("v1_g0_2048_L16_trit5_D256", 2048, 16, "trit5", 256),
    ]
    for arm, C, L, wfmt, D in configs:
        rec, _ = run_hd_tm_v1(
            ["--arm", arm, "--dim", str(D), "--clauses", str(C), "--clause-l", str(L),
             "--w-fmt", wfmt, "--eval-untrained", "--val-bytes", val_bytes],
            pin_core=0,
        )
        assert rec["model_bytes"] <= 298 * 1024, f"{arm} exceeded 298 KiB: {rec['kib']}"
        assert 2.879 <= rec["val_bpb"] <= 3.50, f"Untrained CE fail on {arm}: {rec['val_bpb']}"
        print(f"  [CE/Size OK] {arm}: {rec['kib']:.2f} KiB ({rec['ta_bytes']} TA + {rec['w_bytes']} W), untrained BPB={rec['val_bpb']:.4f}")

    # 3. Bit-exact determinism check (C=2048, trit5, 50K tokens)
    det_args = [
        "--arm", "v1_g0_det", "--dim", "1024", "--clauses", "2048", "--clause-l", "16",
        "--w-fmt", "trit5", "--tol", "0", "--multi-scale", "1",
        "--train-tokens", "50000", "--epochs", "1", "--seed", "1337", "--val-bytes", val_bytes,
    ]
    r1, _ = run_hd_tm_v1(det_args, pin_core=0)
    r2, _ = run_hd_tm_v1(det_args, pin_core=0)
    assert r1["loss_q32"] == r2["loss_q32"] and r1["weight_hash"] == r2["weight_hash"]
    print(f"[v1 Gate 0.3 PASS] Determinism (C=2048 trit5): LOSS_Q32={r1['loss_q32']} BPB={r1['val_bpb']:.4f} HASH={r1['weight_hash']} (50K train={r1['train_ms']}ms)")

    # 4. 1-core decode latency with realistic selective k=6 literals/clause at C=1536 and C=2048
    for C, wfmt, D in [(1536, "tern2", 4096), (2048, "trit5", 1024), (2048, "trit5", 4096)]:
        rec, _ = run_hd_tm_v1(
            ["--arm", f"v1_g0_spd_C{C}_D{D}", "--dim", str(D), "--clauses", str(C),
             "--clause-l", "16", "--w-fmt", wfmt, "--tol", "0", "--multi-scale", "1",
             "--eval-untrained", "--bench-decode-k", "6", "--val-bytes", val_bytes],
            pin_core=0,
        )
        print(f"[v1 Gate 0.4] 1c decode C={C} D={D} ({wfmt}, k=6, Fire={rec['fire_pct']:.2f}%): {rec['us_per_tok']:.2f} us/tok (target <= 15.0)")
        assert rec["us_per_tok"] <= 15.0, f"Decode too slow: {rec['us_per_tok']}"
    print("[v1 Gate 0 PASS] All HD-TM v1 invariants verified!")


if __name__ == "__main__":
    main()
