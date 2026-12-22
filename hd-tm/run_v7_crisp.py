#!/usr/bin/env python3
"""Runner harness for `./hd_tm_v7_crisp` saving unique `results_<arm>.json` files."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

HD_DIR = Path(__file__).resolve().parent
BIN_CRISP = HD_DIR / "hd_tm_v7_crisp"
META_JSON = HD_DIR / "data" / "data_meta.json"


def run_v7_crisp(args: list[str], pin_core: int | None = None) -> tuple[dict, str]:
    cmd = [str(BIN_CRISP)] + args
    if pin_core is not None:
        cmd = ["taskset", "-c", str(pin_core)] + cmd
    proc = subprocess.run(cmd, cwd=str(HD_DIR), capture_output=True, text=True, check=True)
    raw = {}
    for line in proc.stdout.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            raw[k.strip()] = v.strip()

    loss_q32 = int(raw["LOSS_Q32"])
    l1_only_q32 = int(raw["L1_ONLY_LOSS_Q32"])
    top_q32 = int(raw["TOP_LOSS_Q32"])
    mid_q32 = int(raw["MID_LOSS_Q32"])
    coarse_q32 = int(raw["COARSE_LOSS_Q32"])
    fine_q32 = int(raw["FINE_LOSS_Q32"])
    val_bytes = int(raw["VAL_BYTES"])
    val_pred_tokens = int(raw["VAL_PRED_TOKENS"])

    scale = float(1 << 32) * float(val_bytes)
    bpb = float(loss_q32) / scale
    l1_bpb = float(l1_only_q32) / scale
    top_bpb = float(top_q32) / scale
    mid_bpb = float(mid_q32) / scale
    coarse_bpb = float(coarse_q32) / scale
    fine_bpb = float(fine_q32) / scale

    l2_buckets = int(raw["L2_BUCKETS"])
    fire_l1_pct = 100.0 * float(int(raw["FIRE_L1_SUM"])) / float(max(1, int(raw["FIRE_L1_DEN"])))
    fire_l2_pct = (
        100.0 * float(int(raw["FIRE_L2_SUM"])) / float(max(1, int(raw["FIRE_L2_DEN"])))
        if l2_buckets > 0 else 0.0
    )
    l2_b0, l2_b1, l2_b2 = int(raw["L2_B0"]), int(raw["L2_B1"]), int(raw["L2_B2"])
    l2_bk_fire = [
        round(100.0 * float(int(raw["L2_B0_FIRE"])) / float(max(1, val_pred_tokens * l2_b0)), 3) if l2_b0 else 0.0,
        round(100.0 * float(int(raw["L2_B1_FIRE"])) / float(max(1, val_pred_tokens * l2_b1)), 3) if l2_b1 else 0.0,
        round(100.0 * float(int(raw["L2_B2_FIRE"])) / float(max(1, val_pred_tokens * l2_b2)), 3) if l2_b2 else 0.0,
    ]
    l2_mean_abs_vv = (
        float(int(raw["L2_ABS_VV_SUM"])) / float(max(1, val_pred_tokens * 9))
        if l2_buckets > 0 else 0.0
    )

    l1_polar = float(int(raw["L1_POLAR_SUM"])) / float(max(1, int(raw["L1_POLAR_DEN"])))
    l2_pden = int(raw["L2_POLAR_DEN"])
    l2_polar = float(int(raw["L2_POLAR_SUM"])) / float(l2_pden) if l2_pden > 0 else 0.0
    l1_avg_inc = float(int(raw["L1_INC"])) / float(max(1, int(raw["L1_C_TOT"])))
    l2_ctot = int(raw["L2_C_TOT"])
    l2_avg_inc = float(int(raw["L2_INC"])) / float(l2_ctot) if l2_ctot > 0 else 0.0

    l1_top1_pct = 100.0 * float(int(raw["L1_TOP1_HITS"])) / float(max(1, val_pred_tokens))
    bloom_s_fill = 100.0 * float(int(raw["BLOOM_S_FILL_SUM"])) / float(max(1, val_pred_tokens * 256))
    bloom_l_fill = 100.0 * float(int(raw["BLOOM_L_FILL_SUM"])) / float(max(1, val_pred_tokens * 512))

    model_bytes = int(raw["MODEL_BYTES"])
    kib = float(model_bytes) / 1024.0
    mib = kib / 1024.0
    us_per_tok = float(int(raw["DECODE_NS"])) / (1000.0 * float(max(1, val_pred_tokens)))

    rec = {
        "arm": raw["ARM"],
        "kernel": "v7_crisp",
        "D": int(raw["D"]),
        "buckets": int(raw["BUCKETS"]),
        "shared_trunk": int(raw["SHARED_TRUNK"]),
        "dual_key": int(raw["DUAL_KEY"]),
        "top_i8": int(raw["TOP_I8"]),
        "l2_buckets": l2_buckets,
        "l2_clauses": int(raw["L2_CLAUSES"]),
        "l2_top_i8": int(raw["L2_TOP_I8"]),
        "l2_iface": int(raw["L2_IFACE"]),
        "crisp_skip_lag0": int(raw["CRISP_SKIP_LAG0"]),
        "crisp_use_ind": int(raw["CRISP_USE_IND"]),
        "bloom_ws": int(raw["BLOOM_WS"]),
        "bloom_wl": int(raw["BLOOM_WL"]),
        "bloom_k": int(raw["BLOOM_K"]),
        "l2_combine": int(raw["L2_COMBINE"]),
        "l1_loss_mode": int(raw["L1_LOSS_MODE"]),
        "l2_tol": int(raw["L2_TOL"]),
        "C_l1_active": int(raw["C_L1_ACTIVE"]),
        "C_l2_active": int(raw["C_L2_ACTIVE"]),
        "C_total": int(raw["C_TOTAL"]),
        "induct": int(raw["INDUCT"]),
        "seed": int(raw["SEED"]),
        "train_tokens": int(raw["TRAIN_TOKENS"]),
        "epochs": int(raw["EPOCHS"]),
        "l1_bytes": int(raw["L1_BYTES"]),
        "l2_bytes": int(raw["L2_BYTES"]),
        "ind_bytes": int(raw["IND_BYTES"]),
        "model_bytes": model_bytes,
        "kib": round(kib, 3),
        "mib": round(mib, 4),
        "loss_q32": loss_q32,
        "l1_only_loss_q32": l1_only_q32,
        "val_pred_tokens": val_pred_tokens,
        "val_bytes": val_bytes,
        "val_bpb": round(bpb, 6),
        "l1_only_bpb": round(l1_bpb, 6),
        "l2_delta_bpb": round(bpb - l1_bpb, 6),
        "top_bpb": round(top_bpb, 6),
        "mid_bpb": round(mid_bpb, 6),
        "coarse_bpb": round(coarse_bpb, 6),
        "fine_bpb": round(fine_bpb, 6),
        "fire_l1_pct": round(fire_l1_pct, 3),
        "fire_l2_pct": round(fire_l2_pct, 3),
        "l2_bank_fire_pct": l2_bk_fire,
        "l2_mean_abs_vv": round(l2_mean_abs_vv, 3),
        "l1_top1_acc_pct": round(l1_top1_pct, 3),
        "bloom_s_fill_pct": round(bloom_s_fill, 3),
        "bloom_l_fill_pct": round(bloom_l_fill, 3),
        "l2_zero_cnt": int(raw["L2_ZERO_CNT"]),
        "fine_zero_cnt": int(raw["FINE_ZERO_CNT"]),
        "l1_polar": round(l1_polar, 3),
        "l2_polar": round(l2_polar, 3),
        "l1_avg_inc": round(l1_avg_inc, 3),
        "l2_avg_inc": round(l2_avg_inc, 3),
        "us_per_tok": round(us_per_tok, 4),
        "train_ms": int(raw["TRAIN_MS"]),
        "weight_hash": raw["WEIGHT_HASH"],
        "stderr": proc.stderr.strip(),
    }
    return rec, proc.stderr


def main() -> None:
    meta = json.loads(META_JSON.read_text(encoding="utf-8"))
    val_bytes = str(meta["val_bytes"])
    args = list(sys.argv[1:])
    pin_core = None
    if "--pin-core" in args:
        idx = args.index("--pin-core")
        pin_core = int(args[idx + 1])
        del args[idx : idx + 2]
    if "--val-bytes" not in args:
        args += ["--val-bytes", val_bytes]

    rec, stderr = run_v7_crisp(args, pin_core=pin_core)
    if stderr:
        print(stderr, file=sys.stderr)

    out_path = HD_DIR / f"results_{rec['arm']}.json"
    out_path.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print(
        f"[{rec['arm']}] MiB={rec['mib']:.4f} ({rec['model_bytes']}B) Val BPB={rec['val_bpb']:.4f} "
        f"(L1={rec['l1_only_bpb']:.4f} L2_d={rec['l2_delta_bpb']:+.4f} | "
        f"d0..6={rec['coarse_bpb']:.4f} d7..8={rec['fine_bpb']:.4f}) | "
        f"1c={rec['us_per_tok']:.2f} us/tok | F1={rec['fire_l1_pct']:.2f}% F2={rec['fire_l2_pct']:.2f}% "
        f"(bk={rec['l2_bank_fire_pct'][0]:.2f}/{rec['l2_bank_fire_pct'][1]:.2f}/{rec['l2_bank_fire_pct'][2]:.2f}%) | "
        f"top1={rec['l1_top1_acc_pct']:.1f}% bloom={rec['bloom_s_fill_pct']:.1f}/{rec['bloom_l_fill_pct']:.1f}% | "
        f"Pol1={rec['l1_polar']:.1f} Pol2={rec['l2_polar']:.1f} (inc2={rec['l2_avg_inc']:.2f}) | "
        f"Train={rec['train_ms']/1000.0:.1f}s | Hash={rec['weight_hash']}"
    )
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
