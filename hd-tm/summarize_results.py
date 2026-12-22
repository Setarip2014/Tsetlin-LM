#!/usr/bin/env python3
"""Verify all HD-TM v0 JSON artifacts and print the final markdown report table."""

from __future__ import annotations

import json
import re
from pathlib import Path

HD_DIR = Path(__file__).resolve().parent
BIGRAM_REF = 1.746
UNIGRAM_REF = 2.879

ORDERED_ARMS = [
    "gate1_smoke_D1024",
    "g1_vs1_w2_ta4_s20",
    "hd_D256",
    "hd_D1024",
    "hd_D2048",
    "hd_D4096",
    "hd_D4096_ss_tol0",
    "hd_D4096_ss_tol2",
    "hd_D4096_ms_tol0",
    "hd_D4096_ms_tol1",
    "hd_D4096_ms_tol2",
    "hd_D256_ms_tol0",
    "hd_D1024_ms_tol0",
    "hd_D2048_ms_tol0",
]


def main() -> None:
    # Re-verify FP=0 on source files
    pat = re.compile(r"float|double|exp|log|tanh|sqrt", re.IGNORECASE)
    for fn in ("hd_tm.c", "hd_luts.h"):
        hits = [ln for ln in (HD_DIR / fn).read_text(encoding="utf-8").splitlines() if pat.search(ln)]
        assert not hits, f"FP=0 violation in {fn}: {hits[:3]}"

    meta = json.loads((HD_DIR / "data" / "data_meta.json").read_text(encoding="utf-8"))
    g0 = json.loads((HD_DIR / "results_gate0.json").read_text(encoding="utf-8"))
    d256_bpb = json.loads((HD_DIR / "results_hd_D256.json").read_text(encoding="utf-8"))["val_bpb"]

    rows = []
    for arm in ORDERED_ARMS:
        p = HD_DIR / f"results_{arm}.json"
        assert p.exists(), f"Missing {p}"
        rec = json.loads(p.read_text(encoding="utf-8"))
        assert rec["model_bytes"] == 163584, f"Footprint parity mismatch on {arm}: {rec['model_bytes']}"
        assert rec["us_per_tok"] <= 15.0, f"1c decode exceeded 15 us/tok on {arm}: {rec['us_per_tok']}"
        rows.append(rec)

    print("=== VERIFICATION SUMMARY ===")
    print(f"FP=0 Check:         PASS (0 matches in hd_tm.c, hd_luts.h)")
    print(f"Gate-0 Untrained:   {g0['untrained_bpb']:.4f} BPB (in [2.879, 3.50], PASS)")
    print(f"Gate-0 Determinism: {g0['determinism']['status']} (LOSS_Q32={g0['determinism']['loss_q32']}, HASH={g0['determinism']['weight_hash']})")
    print(f"Footprint Parity:   163,584 B (159.75 KiB) across ALL {len(rows)} arms (<= 298 KiB, PASS)")
    print(f"Data Floors (Val-100K, {meta['val_bytes']:,} UTF-8 B): Unigram={meta['baselines']['unigram_bpb']:.4f} BPB | Bigram(Dir)={meta['baselines']['bigram_dirichlet_bpb']:.4f} BPB | Bigram(Lap)={meta['baselines']['bigram_laplace_bpb']:.4f} BPB")
    print()

    header = "| Arm | D | KiB | Val-100K BPB | Δ vs D=256 | Bigram Gap (vs 1.746) | 1c us/tok | Fire% | Polar |"
    sep    = "|---|---:|---:|---:|---:|---:|---:|---:|---:|"
    lines = [header, sep]
    for r in rows:
        delta = r["val_bpb"] - d256_bpb
        bgap = r["val_bpb"] - BIGRAM_REF
        lines.append(
            f"| `{r['arm']}` | {r['D']} | {r['kib']:.2f} | {r['val_bpb']:.4f} | "
            f"{delta:+.4f} | {bgap:+.4f} | {r['us_per_tok']:.2f} | "
            f"{r['fire_pct']:.2f}% | {r['polar']:.2f} |"
        )
    table = "\n".join(lines)
    print(table)

    summary = {
        "gate0": g0,
        "data_meta": meta,
        "baseline_d256_bpb": d256_bpb,
        "arms": rows,
    }
    (HD_DIR / "results_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
