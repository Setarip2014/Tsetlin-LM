#!/usr/bin/env python3
"""Run uncontended solo 1-core decode verification (--epochs 0) on all 6 HD-TM v8 showdown checkpoints."""

from __future__ import annotations

import json
from pathlib import Path
from run_v8 import HD_DIR, META_JSON, run_v8

SPECS = [
    (
        "v8_full_97_3_featonly",
        [
            "--buckets", "16", "--dual-key", "1", "--top-i8", "1", "--shared-trunk", "0",
            "--l2-buckets", "1", "--l2-clauses", "1024", "--l2-top-i8", "1", "--l2-route", "lag0",
            "--l2-iface", "1", "--l2-tol", "0", "--crisp-skip-lag0", "1", "--crisp-use-ind", "1",
            "--l1-loss-mode", "0",
            "--l2-vmul-top", "2", "--l2-vmul", "6", "--l2-vmul-fine", "8",
            "--l2-vreg", "24", "--l2-vreg-fine", "12", "--l2-max-vv", "24",
            "--l2-k-nf0", "5", "--l2-k-nf1", "7", "--l2-k-nf2", "7",
            "--l2-ta-cap0", "3", "--l2-ta-cap1", "6", "--l2-ta-cap2", "3",
            "--l2-w-shift-delta", "1", "--l2-ta-shift-delta", "1",
            "--popcnt-ret", "1", "--ret-vote", "0",
            "--ret-thr-p", "54", "--ret-thr-e", "36", "--ret-thr-j", "66",
            "--induct", "1", "--seed", "42",
        ],
    ),
    (
        "v8_full_97_3_popcnt",
        [
            "--buckets", "16", "--dual-key", "1", "--top-i8", "1", "--shared-trunk", "0",
            "--l2-buckets", "1", "--l2-clauses", "1024", "--l2-top-i8", "0", "--l2-route", "lag0",
            "--l2-iface", "1", "--l2-tol", "0", "--crisp-skip-lag0", "1", "--crisp-use-ind", "1",
            "--l1-loss-mode", "0",
            "--l2-vmul-top", "8", "--l2-vmul", "8", "--l2-vmul-fine", "10",
            "--l2-vreg", "24", "--l2-vreg-fine", "12", "--l2-max-vv", "24",
            "--l2-k-nf0", "5", "--l2-k-nf1", "7", "--l2-k-nf2", "7",
            "--l2-ta-cap0", "3", "--l2-ta-cap1", "6", "--l2-ta-cap2", "3",
            "--l2-w-shift-delta", "1", "--l2-ta-shift-delta", "1",
            "--popcnt-ret", "1", "--ret-vote", "1",
            "--ret-thr-p", "54", "--ret-thr-e", "36", "--ret-thr-j", "66",
            "--ret-shift", "7", "--ret-reg", "16", "--ret-max-vv", "24",
            "--induct", "1", "--seed", "42",
        ],
    ),
    (
        "v8_full_73_27_d03_featonly",
        [
            "--buckets", "12", "--dual-key", "1", "--top-i8", "1",
            "--shared-trunk", "1", "--trunk-top-i8", "0", "--trunk-additive", "1",
            "--l2-buckets", "16", "--l2-clauses", "512", "--l2-top-i8", "1", "--l2-route", "d03",
            "--l2-iface", "1", "--l2-tol", "0", "--crisp-skip-lag0", "1", "--crisp-use-ind", "1",
            "--l1-loss-mode", "0",
            "--l2-vmul-top", "4", "--l2-vmul", "10", "--l2-vmul-fine", "12",
            "--l2-vreg", "12", "--l2-vreg-fine", "6", "--l2-max-vv", "32",
            "--l2-k-nf0", "5", "--l2-k-nf1", "7", "--l2-k-nf2", "7",
            "--l2-ta-cap0", "3", "--l2-ta-cap1", "6", "--l2-ta-cap2", "3",
            "--l2-w-shift-delta", "0", "--l2-ta-shift-delta", "0",
            "--popcnt-ret", "1", "--ret-vote", "0",
            "--ret-thr-p", "54", "--ret-thr-e", "36", "--ret-thr-j", "66",
            "--induct", "1", "--seed", "42",
        ],
    ),
    (
        "v8_full_73_27_d03_noret",
        [
            "--buckets", "12", "--dual-key", "1", "--top-i8", "1",
            "--shared-trunk", "1", "--trunk-top-i8", "0", "--trunk-additive", "1",
            "--l2-buckets", "16", "--l2-clauses", "512", "--l2-top-i8", "1", "--l2-route", "d03",
            "--l2-iface", "1", "--l2-tol", "0", "--crisp-skip-lag0", "1", "--crisp-use-ind", "1",
            "--l1-loss-mode", "0",
            "--l2-vmul-top", "4", "--l2-vmul", "10", "--l2-vmul-fine", "12",
            "--l2-vreg", "12", "--l2-vreg-fine", "6", "--l2-max-vv", "32",
            "--l2-k-nf0", "5", "--l2-k-nf1", "7", "--l2-k-nf2", "7",
            "--l2-ta-cap0", "3", "--l2-ta-cap1", "6", "--l2-ta-cap2", "3",
            "--l2-w-shift-delta", "0", "--l2-ta-shift-delta", "0",
            "--popcnt-ret", "0", "--induct", "1", "--seed", "42",
        ],
    ),
    (
        "v8_full_73_27_d03_popcnt",
        [
            "--buckets", "12", "--dual-key", "1", "--top-i8", "1",
            "--shared-trunk", "1", "--trunk-top-i8", "0", "--trunk-additive", "1",
            "--l2-buckets", "16", "--l2-clauses", "512", "--l2-top-i8", "1", "--l2-route", "d03",
            "--l2-iface", "1", "--l2-tol", "0", "--crisp-skip-lag0", "1", "--crisp-use-ind", "1",
            "--l1-loss-mode", "0",
            "--l2-vmul-top", "4", "--l2-vmul", "10", "--l2-vmul-fine", "12",
            "--l2-vreg", "12", "--l2-vreg-fine", "6", "--l2-max-vv", "32",
            "--l2-k-nf0", "5", "--l2-k-nf1", "7", "--l2-k-nf2", "7",
            "--l2-ta-cap0", "3", "--l2-ta-cap1", "6", "--l2-ta-cap2", "3",
            "--l2-w-shift-delta", "0", "--l2-ta-shift-delta", "0",
            "--popcnt-ret", "1", "--ret-vote", "1",
            "--ret-thr-p", "54", "--ret-thr-e", "36", "--ret-thr-j", "66",
            "--ret-shift", "7", "--ret-reg", "16", "--ret-max-vv", "24",
            "--induct", "1", "--seed", "42",
        ],
    ),
    (
        "v8_full_50_50_d03_popcnt",
        [
            "--buckets", "8", "--dual-key", "1", "--top-i8", "1",
            "--shared-trunk", "1", "--trunk-top-i8", "0", "--trunk-additive", "1",
            "--l2-buckets", "16", "--l2-clauses", "1024", "--l2-top-i8", "1", "--l2-route", "d03",
            "--l2-iface", "1", "--l2-tol", "0", "--crisp-skip-lag0", "1", "--crisp-use-ind", "1",
            "--l1-loss-mode", "0",
            "--l2-vmul-top", "4", "--l2-vmul", "10", "--l2-vmul-fine", "12",
            "--l2-vreg", "16", "--l2-vreg-fine", "8", "--l2-max-vv", "32",
            "--l2-k-nf0", "5", "--l2-k-nf1", "7", "--l2-k-nf2", "7",
            "--l2-ta-cap0", "3", "--l2-ta-cap1", "6", "--l2-ta-cap2", "3",
            "--l2-w-shift-delta", "0", "--l2-ta-shift-delta", "0",
            "--popcnt-ret", "1", "--ret-vote", "1",
            "--ret-thr-p", "54", "--ret-thr-e", "36", "--ret-thr-j", "66",
            "--ret-shift", "7", "--ret-reg", "16", "--ret-max-vv", "24",
            "--induct", "1", "--seed", "42",
        ],
    ),
]


def main() -> None:
    val_bytes = str(json.loads(META_JSON.read_text(encoding="utf-8"))["val_bytes"])
    for arm, base_args in SPECS:
        ckpt = HD_DIR / f"ckpt_{arm}_ep4.bin"
        assert ckpt.exists(), f"Missing {ckpt}"
        orig = json.loads((HD_DIR / f"results_{arm}.json").read_text(encoding="utf-8"))
        idle_arm = f"{arm}_idle1c"
        args = ["--arm", idle_arm, "--load-ckpt", str(ckpt), "--epochs", "0", "--val-bytes", val_bytes] + base_args
        rec, _ = run_v8(args, pin_core=0)
        assert rec["loss_q32"] == orig["loss_q32"], f"{arm}: LOSS_Q32 mismatch"
        assert rec["l1_only_loss_q32"] == orig["l1_only_loss_q32"], f"{arm}: L1_ONLY mismatch"
        assert rec["l1_ret_loss_q32"] == orig["l1_ret_loss_q32"], f"{arm}: L1_RET mismatch"
        assert rec["weight_hash"] == orig["weight_hash"], f"{arm}: HASH mismatch"
        out_p = HD_DIR / f"results_{idle_arm}.json"
        out_p.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        print(
            f"[SOLO 1c] {arm:28s} BPB={rec['val_bpb']:.4f} (L1={rec['l1_only_bpb']:.4f} "
            f"RET_d={rec['ret_delta_bpb']:+.4f} L2_d={rec['l2_delta_bpb']:+.4f}) | "
            f"1c={rec['us_per_tok']:.2f} us/tok | BIT-EXACT OK"
        )


if __name__ == "__main__":
    main()
