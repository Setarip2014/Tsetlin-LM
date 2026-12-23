#!/usr/bin/env python3
"""Runner and Gate 0 verifier for `./hd_tm_v9` saving unique `results_<arm>.json` files."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HD_DIR = Path(__file__).resolve().parent
BIN_V9 = HD_DIR / "hd_tm_v9"
META_JSON = HD_DIR / "data" / "data_meta.json"
ROUTE_NAMES = {0: "lag0", 1: "d03", 2: "vpred", 3: "ret"}
BB_HEAD_NAMES = ["CONT", "PRIM", "REC", "SEC", "ROLE", "PRON", "SUPP"]

FP_SRC_RE = re.compile(r"\b(float|double|exp|log|tanh|sqrt)\b", re.I)
FP_ASM_RE = re.compile(
    r"^(v?(add|sub|mul|div|sqrt|fmadd|fmsub|fnmadd|fnmsub|max|min|comi|ucomi|cvt\w*)(ss|sd|ps|pd)|"
    r"f(ld|st|stp|add|sub|mul|div|com|comp|chs|abs|sqrt|sin|cos|yl2x).*)$"
)


def parse_v9_output(stdout: str, stderr: str) -> dict:
    raw = {}
    for line in stdout.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            raw[k.strip()] = v.strip()

    loss_q32 = int(raw["LOSS_Q32"])
    l1_only_q32 = int(raw["L1_ONLY_LOSS_Q32"])
    l1_ret_q32 = int(raw["L1_RET_LOSS_Q32"])
    l1_bb_q32 = int(raw["L1_BB_LOSS_Q32"])
    top_q32 = int(raw["TOP_LOSS_Q32"])
    mid_q32 = int(raw["MID_LOSS_Q32"])
    coarse_q32 = int(raw["COARSE_LOSS_Q32"])
    fine_q32 = int(raw["FINE_LOSS_Q32"])
    val_bytes = int(raw["VAL_BYTES"])
    val_pred_tokens = int(raw["VAL_PRED_TOKENS"])

    scale = float(1 << 32) * float(val_bytes)
    bpb = float(loss_q32) / scale
    l1_bpb = float(l1_only_q32) / scale
    l1_ret_bpb = float(l1_ret_q32) / scale
    l1_bb_bpb = float(l1_bb_q32) / scale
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
    ret_mean_abs_vv = float(int(raw["RET_ABS_VV_SUM"])) / float(max(1, val_pred_tokens * 9))
    bb_mean_abs_vv = float(int(raw["BB_ABS_VV_SUM"])) / float(max(1, val_pred_tokens * 9))

    l1_polar = float(int(raw["L1_POLAR_SUM"])) / float(max(1, int(raw["L1_POLAR_DEN"])))
    l2_pden = int(raw["L2_POLAR_DEN"])
    l2_polar = float(int(raw["L2_POLAR_SUM"])) / float(l2_pden) if l2_pden > 0 else 0.0
    l1_avg_inc = float(int(raw["L1_INC"])) / float(max(1, int(raw["L1_C_TOT"])))
    l2_ctot = int(raw["L2_C_TOT"])
    l2_avg_inc = float(int(raw["L2_INC"])) / float(l2_ctot) if l2_ctot > 0 else 0.0

    l1_top1_pct = 100.0 * float(int(raw["L1_TOP1_HITS"])) / float(max(1, val_pred_tokens))

    bb_match = [int(raw[f"BB_MATCH_{h}"]) for h in range(7)]
    bb_hit = [int(raw[f"BB_HIT_{h}"]) for h in range(7)]
    bb_prec = [round(100.0 * bb_hit[h] / max(1, bb_match[h]), 2) if bb_match[h] else 0.0 for h in range(7)]

    model_bytes = int(raw["MODEL_BYTES"])
    kib = float(model_bytes) / 1024.0
    mib = kib / 1024.0
    us_per_tok = float(int(raw["DECODE_NS"])) / (1000.0 * float(max(1, val_pred_tokens)))
    l2_route_id = int(raw["L2_ROUTE"])

    return {
        "arm": raw["ARM"],
        "kernel": "v9",
        "D": int(raw["D"]),
        "buckets": int(raw["BUCKETS"]),
        "shared_trunk": int(raw["SHARED_TRUNK"]),
        "dual_key": int(raw["DUAL_KEY"]),
        "top_i8": int(raw["TOP_I8"]),
        "l2_buckets": l2_buckets,
        "l2_clauses": int(raw["L2_CLAUSES"]),
        "l2_top_i8": int(raw["L2_TOP_I8"]),
        "l2_iface": int(raw["L2_IFACE"]),
        "l2_route": ROUTE_NAMES.get(l2_route_id, str(l2_route_id)),
        "popcnt_ret": int(raw["POPCNT_RET"]),
        "ret_win": int(raw["RET_WIN"]),
        "ret_vote": int(raw["RET_VOTE"]),
        "bb_native": int(raw["BB_NATIVE"]),
        "bb_vote": int(raw["BB_VOTE"]),
        "crisp_skip_lag0": int(raw["CRISP_SKIP_LAG0"]),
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
        "ret_bytes": int(raw["RET_BYTES"]),
        "bb_bytes": int(raw["BB_BYTES"]),
        "model_bytes": model_bytes,
        "kib": round(kib, 3),
        "mib": round(mib, 4),
        "loss_q32": loss_q32,
        "l1_only_loss_q32": l1_only_q32,
        "l1_ret_loss_q32": l1_ret_q32,
        "l1_bb_loss_q32": l1_bb_q32,
        "val_pred_tokens": val_pred_tokens,
        "val_bytes": val_bytes,
        "val_bpb": round(bpb, 6),
        "l1_only_bpb": round(l1_bpb, 6),
        "l1_ret_bpb": round(l1_ret_bpb, 6),
        "l1_bb_bpb": round(l1_bb_bpb, 6),
        "bb_delta_bpb": round(l1_bb_bpb - l1_ret_bpb, 6),
        "l2_delta_bpb": round(bpb - l1_bb_bpb, 6),
        "total_delta_vs_l1_bpb": round(bpb - l1_bpb, 6),
        "top_bpb": round(top_bpb, 6),
        "mid_bpb": round(mid_bpb, 6),
        "coarse_bpb": round(coarse_bpb, 6),
        "fine_bpb": round(fine_bpb, 6),
        "fire_l1_pct": round(fire_l1_pct, 3),
        "fire_l2_pct": round(fire_l2_pct, 3),
        "l2_bank_fire_pct": l2_bk_fire,
        "l2_mean_abs_vv": round(l2_mean_abs_vv, 3),
        "ret_mean_abs_vv": round(ret_mean_abs_vv, 3),
        "bb_mean_abs_vv": round(bb_mean_abs_vv, 3),
        "bb_match_cnt": bb_match,
        "bb_hit_cnt": bb_hit,
        "bb_prec_pct": bb_prec,
        "bb_ungr_cnt": int(raw["BB_UNGR_CNT"]),
        "bb_gclash_cnt": int(raw["BB_GCLASH_CNT"]),
        "l1_top1_acc_pct": round(l1_top1_pct, 3),
        "l1_polar": round(l1_polar, 3),
        "l2_polar": round(l2_polar, 3),
        "l1_avg_inc": round(l1_avg_inc, 3),
        "l2_avg_inc": round(l2_avg_inc, 3),
        "us_per_tok": round(us_per_tok, 4),
        "train_ms": int(raw["TRAIN_MS"]),
        "weight_hash": raw["WEIGHT_HASH"],
        "stderr": stderr.strip(),
    }


def run_v9(args: list[str], pin_core: int | None = None) -> tuple[dict, str]:
    cmd = [str(BIN_V9)] + args
    if pin_core is not None:
        cmd = ["taskset", "-c", str(pin_core)] + cmd
    proc = subprocess.run(cmd, cwd=str(HD_DIR), capture_output=True, text=True, check=True)
    return parse_v9_output(proc.stdout, proc.stderr), proc.stderr


def run_gate0() -> None:
    meta = json.loads(META_JSON.read_text(encoding="utf-8"))
    val_bytes = str(meta["val_bytes"])

    # 1. Source & asm FP=0 audit
    src_hits = {}
    for fn in ["hd_tm_v9.c", "stream_bb512.h", "hd_luts.h", "../alien-tm/bpe512_morph.h"]:
        p = (HD_DIR / fn).resolve()
        hits = []
        for idx, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if FP_SRC_RE.search(line):
                hits.append(f"L{idx}: {line.strip()}")
        src_hits[fn] = len(hits)
        assert len(hits) == 0, f"FP violation in {fn}: {hits[:5]}"

    asm = subprocess.check_output(["objdump", "-d", str(BIN_V9)], text=True)
    fp_insns = []
    for line in asm.splitlines():
        parts = line.split("\t")
        if len(parts) >= 3:
            mnem = parts[2].strip().split()[0]
            if FP_ASM_RE.match(mnem):
                fp_insns.append(line.strip())
    assert len(fp_insns) == 0, f"FP CPU instructions found: {fp_insns[:10]}"

    base = [
        "--dim", "4096", "--buckets", "16", "--dual-key", "1", "--top-i8", "1",
        "--ctx-mode", "4gram_slow", "--tol", "0",
        "--l2-buckets", "1", "--l2-clauses", "1024", "--l2-top-i8", "1",
        "--l2-iface", "1", "--crisp-skip-lag0", "1",
        "--popcnt-ret", "1", "--ret-vote", "0",
        "--bb-native", "1", "--bb-vote", "1", "--bb-shift", "3",
        "--induct", "1", "--seed", "42", "--val-bytes", val_bytes,
    ]

    # 2. Untrained CE sanity + exact footprint
    r_unt, _ = run_v9(["--arm", "v9_g0_untrained", "--eval-untrained"] + base, pin_core=0)
    assert 2.879 <= r_unt["val_bpb"] <= 3.50, f"Untrained Val BPB out of bounds: {r_unt['val_bpb']}"
    assert r_unt["bb_bytes"] == 504, f"Expected 504 bb_bytes, got {r_unt['bb_bytes']}"
    assert r_unt["model_bytes"] == 5372964 + 504, f"Unexpected model_bytes: {r_unt['model_bytes']}"

    # 3. Bit-exact determinism + 1+1 checkpoint save/resume
    with tempfile.TemporaryDirectory() as td:
        ckpt1 = str(Path(td) / "ep1.bin")
        r_a, _ = run_v9(["--arm", "v9_g0_det_a", "--train-tokens", "50000", "--epochs", "2"] + base, pin_core=0)
        r_b, _ = run_v9(["--arm", "v9_g0_det_b", "--train-tokens", "50000", "--epochs", "2"] + base, pin_core=0)
        assert r_a["loss_q32"] == r_b["loss_q32"] and r_a["weight_hash"] == r_b["weight_hash"], "Determinism FAILED!"

        run_v9(["--arm", "v9_g0_ckpt1", "--train-tokens", "50000", "--epochs", "1", "--save-ckpt", ckpt1] + base, pin_core=0)
        r_res, _ = run_v9(["--arm", "v9_g0_res2", "--train-tokens", "50000", "--epochs", "2", "--load-ckpt", ckpt1] + base, pin_core=0)
        assert r_res["loss_q32"] == r_a["loss_q32"] and r_res["weight_hash"] == r_a["weight_hash"], "Checkpoint resume NOT bit-exact!"

    # 4. 1-core decode speed benchmark (synthetic k=6 active literals)
    r_spd, _ = run_v9(["--arm", "v9_g0_speed", "--eval-untrained", "--bench-decode-k", "6"] + base, pin_core=0)

    out = {
        "gate0": "PASS",
        "fp_src_hits": src_hits,
        "fp_asm_insns": len(fp_insns),
        "untrained_val_bpb": r_unt["val_bpb"],
        "model_bytes": r_unt["model_bytes"],
        "bb_bytes": r_unt["bb_bytes"],
        "det_loss_q32": r_a["loss_q32"],
        "det_val_bpb": r_a["val_bpb"],
        "det_weight_hash": r_a["weight_hash"],
        "ckpt_resume_exact": True,
        "decode_us_per_tok_k6": r_spd["us_per_tok"],
    }
    out_path = HD_DIR / "results_v9_gate0.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))
    print(f"Saved -> {out_path}")


def main() -> None:
    if len(sys.argv) >= 2 and sys.argv[1] == "--gate0":
        run_gate0()
        return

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

    rec, stderr = run_v9(args, pin_core=pin_core)
    if stderr:
        print(stderr, file=sys.stderr)

    out_path = HD_DIR / f"results_{rec['arm']}.json"
    out_path.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print(
        f"[{rec['arm']}] MiB={rec['mib']:.4f} ({rec['model_bytes']}B, BB={rec['bb_bytes']}B) "
        f"Val BPB={rec['val_bpb']:.4f} (L1={rec['l1_only_bpb']:.4f} BB_d={rec['bb_delta_bpb']:+.4f} "
        f"L2_d={rec['l2_delta_bpb']:+.4f} | d0..6={rec['coarse_bpb']:.4f} d7..8={rec['fine_bpb']:.4f}) | "
        f"1c={rec['us_per_tok']:.2f} us/tok | F1={rec['fire_l1_pct']:.2f}% F2={rec['fire_l2_pct']:.2f}% | "
        f"Pol1={rec['l1_polar']:.1f} Pol2={rec['l2_polar']:.1f} | "
        f"BB|vv|={rec['bb_mean_abs_vv']:.2f} ungr={rec['bb_ungr_cnt']} gcl={rec['bb_gclash_cnt']} | "
        f"Train={rec['train_ms']/1000.0:.1f}s | Hash={rec['weight_hash']}"
    )
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
