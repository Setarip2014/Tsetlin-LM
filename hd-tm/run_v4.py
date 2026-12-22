#!/usr/bin/env python3
"""Runner harness for `./hd_tm_v4` saving unique `results_<arm>.json` files."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

HD_DIR = Path(__file__).resolve().parent
BIN_V4 = HD_DIR / "hd_tm_v4"
META_JSON = HD_DIR / "data" / "data_meta.json"


def run_hd_tm_v4(args: list[str], pin_core: int | None = None) -> tuple[dict, str]:
    cmd = [str(BIN_V4)] + args
    if pin_core is not None:
        cmd = ["taskset", "-c", str(pin_core)] + cmd
    proc = subprocess.run(cmd, cwd=str(HD_DIR), capture_output=True, text=True, check=True)
    raw = {}
    for line in proc.stdout.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            raw[k.strip()] = v.strip()

    loss_q32 = int(raw["LOSS_Q32"])
    coarse_q32 = int(raw["COARSE_LOSS_Q32"])
    fine_q32 = int(raw["FINE_LOSS_Q32"])
    val_bytes = int(raw["VAL_BYTES"])
    val_pred_tokens = int(raw["VAL_PRED_TOKENS"])
    fire_sum = int(raw["FIRE_SUM"])
    fire_fine_sum = int(raw["FIRE_FINE_SUM"])
    fire_den = int(raw["FIRE_DEN"])
    polar_sum = int(raw["POLAR_SUM"])
    polar_den = int(raw["POLAR_DEN"])
    inc_total = int(raw["INC_TOTAL"])
    decode_ns = int(raw["DECODE_NS"])
    model_bytes = int(raw["MODEL_BYTES"])
    c_total = int(raw["C_TOTAL"])
    b0, b1, b2 = int(raw["B0"]), int(raw["B1"]), int(raw["B2"])

    scale = float(1 << 32) * float(val_bytes)
    bpb = float(loss_q32) / scale
    coarse_bpb = float(coarse_q32) / scale
    fine_bpb = float(fine_q32) / scale
    fire_pct = 100.0 * float(fire_sum) / float(max(1, fire_den))
    fire_fine_pct = 100.0 * float(fire_fine_sum) / float(max(1, val_pred_tokens * int(raw["C_FINE"])))
    b0_fire_pct = 100.0 * float(int(raw["BANK0_FIRE"])) / float(max(1, val_pred_tokens * max(1, b0))) if b0 else 0.0
    b1_fire_pct = 100.0 * float(int(raw["BANK1_FIRE"])) / float(max(1, val_pred_tokens * max(1, b1))) if b1 else 0.0
    b2_fire_pct = 100.0 * float(int(raw["BANK2_FIRE"])) / float(max(1, val_pred_tokens * max(1, b2))) if b2 else 0.0
    polar = float(polar_sum) / float(max(1, polar_den))
    avg_inc = float(inc_total) / float(max(1, c_total))
    us_per_tok = float(decode_ns) / (1000.0 * float(max(1, val_pred_tokens)))
    kib = float(model_bytes) / 1024.0
    mib = kib / 1024.0

    wh = [
        [int(x) for x in raw[f"WH_H{h}"].split(",")]
        for h in range(1, 5)
    ]

    rec = {
        "arm": raw["ARM"],
        "ctx_mode": raw["CTX_MODE"],
        "D": int(raw["D"]),
        "buckets": int(raw["BUCKETS"]),
        "C_active": int(raw["C_ACTIVE"]),
        "C_total": c_total,
        "C_fine": int(raw["C_FINE"]),
        "L": int(raw["L"]),
        "b0": b0,
        "b1": b1,
        "b2": b2,
        "b0_pure_lag0": int(raw["B0_PURE_LAG0"]),
        "tol": int(raw["TOL"]),
        "induct": int(raw["INDUCT"]),
        "ind_win": int(raw["IND_WIN"]),
        "sig_mode": int(raw["SIG_MODE"]),
        "vmul": int(raw["VMUL"]),
        "vreg": int(raw["VREG"]),
        "seed": int(raw["SEED"]),
        "train_tokens": int(raw["TRAIN_TOKENS"]),
        "epochs": int(raw["EPOCHS"]),
        "ta_bytes": int(raw["TA_BYTES"]),
        "w_coarse_bytes": int(raw["W_COARSE_BYTES"]),
        "w_fine_bytes": int(raw["W_FINE_BYTES"]),
        "ind_bytes": int(raw["IND_BYTES"]),
        "model_bytes": model_bytes,
        "kib": round(kib, 3),
        "mib": round(mib, 4),
        "loss_q32": loss_q32,
        "coarse_loss_q32": coarse_q32,
        "fine_loss_q32": fine_q32,
        "val_pred_tokens": val_pred_tokens,
        "val_bytes": val_bytes,
        "val_bpb": round(bpb, 6),
        "coarse_bpb": round(coarse_bpb, 6),
        "fine_bpb": round(fine_bpb, 6),
        "fire_pct": round(fire_pct, 3),
        "fire_fine_pct": round(fire_fine_pct, 3),
        "bank_fire_pct": [round(b0_fire_pct, 3), round(b1_fire_pct, 3), round(b2_fire_pct, 3)],
        "fine_zero_cnt": int(raw["FINE_ZERO_CNT"]),
        "polar": round(polar, 3),
        "avg_inc": round(avg_inc, 3),
        "bank_inc": [int(raw["BANK0_INC"]), int(raw["BANK1_INC"]), int(raw["BANK2_INC"])],
        "b1_ch_inc": [int(raw["B1_CH0_INC"]), int(raw["B1_CH1_INC"]), int(raw["B1_CH2_INC"])],
        "ind_match": [int(raw[f"IND_MATCH_{h}"]) for h in range(4)],
        "ind_hit": [int(raw[f"IND_HIT_{h}"]) for h in range(4)],
        "wh": wh,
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

    rec, stderr = run_hd_tm_v4(args, pin_core=pin_core)
    if stderr:
        print(stderr, file=sys.stderr)

    out_path = HD_DIR / f"results_{rec['arm']}.json"
    out_path.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print(
        f"[{rec['arm']}] mode={rec['ctx_mode']} B={rec['buckets']} C_tot={rec['C_total']} MiB={rec['mib']:.2f} "
        f"Val-100K BPB={rec['val_bpb']:.4f} (d0..6={rec['coarse_bpb']:.4f} d7..8={rec['fine_bpb']:.4f}) | "
        f"1c={rec['us_per_tok']:.2f} us/tok | Fire={rec['fire_pct']:.2f}% "
        f"(bk={rec['bank_fire_pct'][0]:.2f}/{rec['bank_fire_pct'][1]:.2f}/{rec['bank_fire_pct'][2]:.2f}%, f0={rec['fine_zero_cnt']}) | "
        f"Polar={rec['polar']:.2f} | AvgInc={rec['avg_inc']:.2f} | "
        f"Train={rec['train_ms']/1000.0:.1f}s | Hash={rec['weight_hash']}"
    )
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
