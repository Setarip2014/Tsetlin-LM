#!/usr/bin/env python3
"""Runner harness for `./hd_tm_v1` saving unique `results_<arm>.json` files."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

HD_DIR = Path(__file__).resolve().parent
BIN_V1 = HD_DIR / "hd_tm_v1"
META_JSON = HD_DIR / "data" / "data_meta.json"


def run_hd_tm_v1(args: list[str], pin_core: int | None = None) -> tuple[dict, str]:
    cmd = [str(BIN_V1)] + args
    if pin_core is not None:
        cmd = ["taskset", "-c", str(pin_core)] + cmd
    proc = subprocess.run(cmd, cwd=str(HD_DIR), capture_output=True, text=True, check=True)
    raw = {}
    for line in proc.stdout.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            raw[k.strip()] = v.strip()

    loss_q32 = int(raw["LOSS_Q32"])
    val_bytes = int(raw["VAL_BYTES"])
    val_pred_tokens = int(raw["VAL_PRED_TOKENS"])
    fire_sum = int(raw["FIRE_SUM"])
    fire_den = int(raw["FIRE_DEN"])
    polar_sum = int(raw["POLAR_SUM"])
    polar_den = int(raw["POLAR_DEN"])
    inc_total = int(raw["INC_TOTAL"])
    inc_fast = int(raw["INC_FAST"])
    inc_slow = int(raw["INC_SLOW"])
    decode_ns = int(raw["DECODE_NS"])
    model_bytes = int(raw["MODEL_BYTES"])
    C = int(raw["C"])

    bpb = float(loss_q32) / (float(1 << 32) * float(val_bytes))
    bpt = float(loss_q32) / (float(1 << 32) * float(val_pred_tokens))
    fire_pct = 100.0 * float(fire_sum) / float(max(1, fire_den))
    polar = float(polar_sum) / float(max(1, polar_den))
    avg_inc = float(inc_total) / float(max(1, C))
    us_per_tok = float(decode_ns) / (1000.0 * float(max(1, val_pred_tokens)))
    kib = float(model_bytes) / 1024.0

    rec = {
        "arm": raw["ARM"],
        "D": int(raw["D"]),
        "C": C,
        "L": int(raw["L"]),
        "w_fmt": raw["W_FMT"],
        "tol": int(raw["TOL"]),
        "decay_sh": int(raw["DECAY_SH"]),
        "multi_scale": int(raw["MULTI_SCALE"]),
        "fast_pool_pct": int(raw["FAST_POOL_PCT"]),
        "sig_mode": int(raw["SIG_MODE"]),
        "vmul": int(raw["VMUL"]),
        "vshift": int(raw["VSHIFT"]),
        "seed": int(raw["SEED"]),
        "train_tokens": int(raw["TRAIN_TOKENS"]),
        "epochs": int(raw["EPOCHS"]),
        "ta_bytes": int(raw["TA_BYTES"]),
        "w_bytes": int(raw["W_BYTES"]),
        "model_bytes": model_bytes,
        "kib": round(kib, 3),
        "loss_q32": loss_q32,
        "val_pred_tokens": val_pred_tokens,
        "val_bytes": val_bytes,
        "val_bpb": round(bpb, 6),
        "val_bpt": round(bpt, 6),
        "fire_pct": round(fire_pct, 3),
        "polar": round(polar, 3),
        "avg_inc": round(avg_inc, 3),
        "inc_fast": inc_fast,
        "inc_slow": inc_slow,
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

    rec, stderr = run_hd_tm_v1(args, pin_core=pin_core)
    if stderr:
        print(stderr, file=sys.stderr)

    out_path = HD_DIR / f"results_{rec['arm']}.json"
    out_path.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print(
        f"[{rec['arm']}] D={rec['D']} C={rec['C']} L={rec['L']} {rec['w_fmt']} "
        f"KiB={rec['kib']:.2f} Val-100K BPB={rec['val_bpb']:.4f} | "
        f"1c={rec['us_per_tok']:.2f} us/tok | Fire={rec['fire_pct']:.2f}% | "
        f"Polar={rec['polar']:.2f} | AvgInc={rec['avg_inc']:.2f} (F={rec['inc_fast']} S={rec['inc_slow']}) | "
        f"Train={rec['train_ms']/1000.0:.1f}s | Hash={rec['weight_hash']}"
    )
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
