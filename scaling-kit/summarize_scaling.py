#!/usr/bin/env python3
"""
summarize_scaling.py — Parse Option B 3x3 Scaling Grid, Continual 30Mx3, and Cold-DRAM Latency JSONs
                       into Markdown scoreboard tables + exact power-law scaling slopes.

Usage:
  python3 summarize_scaling.py --results-dir results_desktop --out results_desktop/SCALING_REPORT.md
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def bpb_of(val_dict: dict, wkey: str, field: str = "bpb_x10000") -> float | None:
    if not val_dict or wkey not in val_dict:
        return None
    v = val_dict[wkey].get(field)
    if v is None:
        return None
    return float(v) / 10000.0


def fmt_bpb(x: float | None) -> str:
    return f"{x:.4f}" if x is not None else "—"


def fit_slope(xs: list[float], ys: list[float]) -> float | None:
    """Ordinary least squares slope of log(y) vs log(x) (negative = steeper loss drop)."""
    pts = [(math.log(x), math.log(y)) for x, y in zip(xs, ys) if x > 0 and y is not None and y > 0]
    if len(pts) < 2:
        return None
    mx = sum(p[0] for p in pts) / len(pts)
    my = sum(p[1] for p in pts) / len(pts)
    num = sum((p[0] - mx) * (p[1] - my) for p in pts)
    den = sum((p[0] - mx) ** 2 for p in pts)
    return num / den if den > 1e-12 else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    rdir = Path(args.results_dir)
    files = sorted(rdir.glob("*.json"))
    data = {}
    for f in files:
        try:
            data[f.stem] = json.loads(f.read_text())
        except Exception as exc:
            print(f"[warn] skipping {f.name}: {exc}")

    tiers = ["14m", "64m", "256m"]
    tier_mib = {"14m": 14.5, "64m": 64.0, "256m": 254.0}
    budgets = ["6m", "25m", "100m"]
    budget_toks = {"6m": 6e6, "25m": 25e6, "100m": 100e6}
    models = [
        ("tm", "Tsetlin (0-FP)"),
        ("tf_fp32", "TF (FP32 parity)"),
        ("tf_bf16", "TF (BF16 parity)"),
    ]

    lines: list[str] = []
    lines.append("# Option B Scaling-Law Showdown Report\n")

    # 1. 3x3 Scaling Grid (W=2048 and W=4096)
    for wkey in ["W2048", "W4096", "W512"]:
        any_w = any(isinstance(d, dict) and wkey in d.get("val", {}) for d in data.values())
        if not any_w:
            continue
        lines.append(f"## 3×3 Scaling Grid — Held-Out Long-Document Eval (`{wkey}`)\n")
        lines.append("| Tier | Tokens | Model | Size (MiB) | Overall BPB | Delayed-Recall BPB | Content BPB | Type 0 | Type 1 | Type 2 `cat3` | Train Time |")
        lines.append("|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
        for tier in tiers:
            for bud in budgets:
                for mkey, mlabel in models:
                    stem = f"grid_{mkey}_{tier}_{bud}"
                    if stem not in data:
                        continue
                    d = data[stem]
                    val = d.get("val", {})
                    ov = bpb_of(val, wkey, "bpb_x10000")
                    rec = bpb_of(val, wkey, "rec_bpb_x10000")
                    con = bpb_of(val, wkey, "content_bpb_x10000")
                    gen = d.get("gen", [])
                    t0 = f"{gen[0]['greedy']}/{gen[0]['n']}" if len(gen) > 0 else "—"
                    t1 = f"{gen[1]['greedy']}/{gen[1]['n']}" if len(gen) > 1 else "—"
                    t2 = f"{gen[2]['cat3']}/{gen[2]['n']} ({100.0 * gen[2]['cat3'] / max(1, gen[2]['n']):.1f}%)" if len(gen) > 2 else "—"
                    mib = d.get("model_bytes", 0) / 1048576.0
                    tms = d.get("train_ms", 0) / 1000.0
                    lines.append(f"| `{tier}` | `{bud}` | {mlabel} | {mib:.2f} | **{fmt_bpb(ov)}** | {fmt_bpb(rec)} | {fmt_bpb(con)} | {t0} | {t1} | {t2} | {tms:.1f}s |")
        lines.append("")

        # Power-law scaling slopes
        lines.append(f"### Scaling Slopes (`{wkey}`, log-log `d log(BPB) / d log(X)`, more negative = steeper scaling)\n")
        lines.append("| Model | Data Slope @ 14m | Data Slope @ 64m | Data Slope @ 256m | Size Slope @ 6M | Size Slope @ 25M | Size Slope @ 100M |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for mkey, mlabel in models:
            ds = []
            for tier in tiers:
                xs, ys = [], []
                for bud in budgets:
                    d = data.get(f"grid_{mkey}_{tier}_{bud}")
                    if d:
                        y = bpb_of(d.get("val", {}), wkey)
                        if y is not None:
                            xs.append(budget_toks[bud]); ys.append(y)
                s = fit_slope(xs, ys)
                ds.append(f"{s:+.4f}" if s is not None else "—")
            ss = []
            for bud in budgets:
                xs, ys = [], []
                for tier in tiers:
                    d = data.get(f"grid_{mkey}_{tier}_{bud}")
                    if d:
                        y = bpb_of(d.get("val", {}), wkey)
                        if y is not None:
                            xs.append(d.get("model_bytes", tier_mib[tier] * 1048576.0)); ys.append(y)
                s = fit_slope(xs, ys)
                ss.append(f"{s:+.4f}" if s is not None else "—")
            lines.append(f"| {mlabel} | {ds[0]} | {ds[1]} | {ds[2]} | {ss[0]} | {ss[1]} | {ss[2]} |")
        lines.append("")

    # 2. Continual Learning (30M x 3)
    cont_keys = [k for k in sorted(data) if k.startswith("cont_")]
    if cont_keys:
        lines.append("## Continual Learning Track (Domain A Wiki → Domain B UltraChat → Domain C FineWeb-Edu, 0 Replay)\n")
        lines.append("| Arm | Size (MiB) | Dom A (final) | Dom A Forget | Dom B (final) | Dom B Forget | Dom C (plasticity) | **3-Dom Avg BPB** | Train Time |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for k in cont_keys:
            d = data[k]
            mat = d.get("continual")
            if not mat or len(mat) < 3:
                continue
            a0 = mat[0][0]["bpb_x10000"] / 10000.0
            a2 = mat[2][0]["bpb_x10000"] / 10000.0
            b1 = mat[1][1]["bpb_x10000"] / 10000.0
            b2 = mat[2][1]["bpb_x10000"] / 10000.0
            c2 = mat[2][2]["bpb_x10000"] / 10000.0
            avg = (a2 + b2 + c2) / 3.0
            mib = d.get("model_bytes", 0) / 1048576.0
            tms = d.get("train_ms", 0) / 1000.0
            lines.append(f"| `{d.get('arm', k)}` | {mib:.2f} | {a2:.4f} | {a2 - a0:+.4f} | {b2:.4f} | {b2 - b1:+.4f} | {c2:.4f} | **{avg:.4f}** | {tms:.1f}s |")
        lines.append("")

    # 3. Cold-DRAM 1-Core CPU Decode Latency
    if "cold_dram_latency" in data:
        lines.append("## Idle 1-Core Cold-DRAM Autoregressive Decode Latency\n")
        lines.append("| Tier | W | Tsetlin (0-FP) µs/tok | TF FP32 µs/tok | Speedup vs FP32 | TF BF16 µs/tok | Speedup vs BF16 |")
        lines.append("|---|---|---:|---:|---:|---:|---:|")
        for r in data["cold_dram_latency"]:
            tm_us = r["tm_us"]
            fp_us = r["tf_fp32_us"]
            bf_us = r["tf_bf16_us"]
            lines.append(f"| `{r['tier']}` | {r['W']} | **{tm_us:.2f}** | {fp_us:.1f} | **{fp_us / max(0.01, tm_us):.1f}×** | {bf_us:.1f} | **{bf_us / max(0.01, tm_us):.1f}×** |")
        lines.append("")

    report = "\n".join(lines)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(report, encoding="utf-8")
        print(f"Wrote scaling report -> {args.out}")
    else:
        print(report)


if __name__ == "__main__":
    main()
