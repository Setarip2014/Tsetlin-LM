#!/usr/bin/env python3
"""Verify all HD-TM v1 results and print unified v0 vs v1 benchmark table."""

from __future__ import annotations

import json
import re
from pathlib import Path

HD_DIR = Path(__file__).resolve().parent
BIGRAM_REF = 1.746
BIGRAM_EMP = 1.6857
UNIGRAM_EMP = 2.8707

ARMS = [
    ("v0", "hd_D256"),
    ("v0", "hd_D4096"),
    ("v0", "hd_D1024_ms_tol0"),
    ("v0", "hd_D4096_ms_tol0"),
    ("v1", "hd_v1_C2048_trit5_D1024_2ep"),
    ("v1", "hd_v1_C1792_hyst2_D1024_2ep"),
    ("v1", "hd_v1_C1360_int3_D1024"),
    ("v1", "hd_v1_C1360_int3_D4096_fp100"),
    ("v1", "hd_v1_C1024_int4_D1024"),
    ("v1", "hd_v1_C1024_int4_D256_fp100"),
    ("v1", "hd_v1_C1024_int4_D4096_k7_fp100"),
    ("v1", "hd_v1_C1024_int4_D4096_fp100"),
    ("v1", "hd_v1_C1024_int4_D4096_w3_s12"),
    ("v1", "hd_v1_C1024_int4_D4096_ms2_w3"),
]


def main() -> None:
    pat = re.compile(r"float|double|exp|log|tanh|sqrt", re.IGNORECASE)
    for fn in ("hd_tm.c", "hd_tm_v1.c", "hd_luts.h"):
        hits = [l for l in (HD_DIR / fn).read_text().splitlines() if pat.search(l)]
        assert not hits, f"FP=0 violation in {fn}"

    v0_best = json.loads((HD_DIR / "results_hd_D1024_ms_tol0.json").read_text())["val_bpb"]

    header = "| Arm | C / L / W | D | KiB | Val-100K BPB | Δ vs v0 Best | Gap vs 1.746 | Gap vs 1.686 | 1c us/tok | Fire% | Polar |"
    sep    = "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    print("FP=0 Check: PASS (0 matches in hd_tm.c, hd_tm_v1.c, hd_luts.h)")
    print(f"Empirical Floors (Val-100K): Unigram={UNIGRAM_EMP:.4f} BPB | Smoothed Bigram={BIGRAM_EMP:.4f} BPB (Ref={BIGRAM_REF:.3f})")
    print()
    print(header)
    print(sep)

    all_recs = []
    for gen, arm in ARMS:
        rec = json.loads((HD_DIR / f"results_{arm}.json").read_text())
        assert rec["model_bytes"] <= 298 * 1024, f"{arm} > 298 KiB"
        assert rec["us_per_tok"] <= 15.0, f"{arm} > 15 us/tok"
        wfmt = rec.get("w_fmt", "int4")
        cfg_str = f"{rec['C']}/{rec['L']}/{wfmt}"
        dv0 = rec["val_bpb"] - v0_best
        gref = rec["val_bpb"] - BIGRAM_REF
        gemp = rec["val_bpb"] - BIGRAM_EMP
        print(
            f"| `{arm}` | {cfg_str} | {rec['D']} | {rec['kib']:.2f} | "
            f"{rec['val_bpb']:.4f} | {dv0:+.4f} | {gref:+.4f} | {gemp:+.4f} | "
            f"{rec['us_per_tok']:.2f} | {rec['fire_pct']:.2f}% | {rec['polar']:.2f} |"
        )
        all_recs.append(rec)

    (HD_DIR / "results_v1_summary.json").write_text(json.dumps(all_recs, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
