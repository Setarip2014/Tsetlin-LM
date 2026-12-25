#!/usr/bin/env python3
"""
probe_cb_scale.py — Evaluate 120M-token M=1024 codebooks across V=8192 / 16384 / 32768
                    against the old 10M/38M V=8192 baseline on:
                      1. Vocabulary <unk> tax reduction
                      2. Set-B 1-of-3 place-synonym oracle (theoretical Type 2 Q0 ceiling!)
                      3. Set-B 1-of-3 entity-synonym oracle (Type 0) & bridge oracle (Type 1)
                      4. Pairwise POPCNT overlap of every Set-B place & animal/person/vehicle pair
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

PLACE_PAIRS = [
    ("lake", "pond"),
    ("forest", "woods"),
    ("town", "village"),
    ("house", "hut"),
    ("mountain", "hill"),
]

ENTITY_PAIRS = [
    ("dog", "puppy"), ("fish", "whale"), ("duck", "frog"),
    ("king", "queen"), ("mom", "mother"), ("doctor", "nurse"), ("scientist", "professor"),
    ("boat", "ship"), ("bike", "bicycle"),
]

OBJ_PAIRS = [
    ("rock", "stone"), ("coin", "medal"), ("hat", "scarf"), ("sword", "spear"),
]


def load_cb(cb_path: Path, vocab_path: Path):
    vocab = [l.strip() for l in vocab_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    w2i = {w: i for i, w in enumerate(vocab)}
    raw = cb_path.read_bytes()
    magic, V, M = struct.unpack("<3I", raw[:12])
    assert magic == 0x43423531 and V == len(vocab)
    mw = M // 64
    arr = np.frombuffer(raw[12:], dtype=np.uint64).reshape(V, mw)
    # Unpack bits to uint8 (V, M) for fast exact dot-product POPCNT
    bits = np.unpackbits(arr.view(np.uint8), axis=1, bitorder="little")
    return vocab, w2i, bits, V, M


def pop(bits: np.ndarray, a: int, b: int) -> int:
    return int(np.dot(bits[a].astype(np.int32), bits[b].astype(np.int32)))


def eval_cb(label: str, cb_path: Path, vocab_path: Path, meta_path: Path | None, cb_json_path: Path | None):
    vocab, w2i, bits, V, M = load_cb(cb_path, vocab_path)

    # Exact 1-of-3 Type 2 place-synonym oracle across ALL (target_pair, direction, distractor1, distractor2) combos
    # Matches prep_scaling_data.py Type 2 exactly: 3 distinct place pairs, query uses synonym of pair 0,
    # facts use original word of each pair (one of the two directions).
    pl_wins = 0
    pl_tot = 0
    per_pair = {}
    for i, (a, b) in enumerate(PLACE_PAIRS):
        pw = 0
        pt = 0
        for q_w, f_w in [(a, b), (b, a)]:
            iq, if0 = w2i[q_w], w2i[f_w]
            ov_true = pop(bits, iq, if0)
            others = [j for j in range(len(PLACE_PAIRS)) if j != i]
            for d1_idx in range(len(others)):
                for d2_idx in range(d1_idx + 1, len(others)):
                    j1, j2 = others[d1_idx], others[d2_idx]
                    for w1 in PLACE_PAIRS[j1]:
                        for w2 in PLACE_PAIRS[j2]:
                            ov1 = pop(bits, iq, w2i[w1])
                            ov2 = pop(bits, iq, w2i[w2])
                            pt += 1
                            pl_tot += 1
                            if ov_true > ov1 and ov_true > ov2:
                                pw += 1
                                pl_wins += 1
        per_pair[f"{a}/{b}"] = {
            "ov": pop(bits, w2i[a], w2i[b]),
            "oracle_1of3_pct": round(100.0 * pw / max(1, pt), 2),
        }

    # Exact 1-of-3 Type 0 entity-synonym oracle across all cross-domain triples
    ent_wins = 0
    ent_tot = 0
    for i, (a, b) in enumerate(ENTITY_PAIRS):
        for q_w, f_w in [(a, b), (b, a)]:
            iq, if0 = w2i[q_w], w2i[f_w]
            ov_true = pop(bits, iq, if0)
            for j1 in range(len(ENTITY_PAIRS)):
                if j1 == i:
                    continue
                for j2 in range(j1 + 1, len(ENTITY_PAIRS)):
                    if j2 == i:
                        continue
                    ov1 = pop(bits, iq, w2i[ENTITY_PAIRS[j1][0]])
                    ov2 = pop(bits, iq, w2i[ENTITY_PAIRS[j2][0]])
                    ent_tot += 1
                    if ov_true > ov1 and ov_true > ov2:
                        ent_wins += 1

    # Exact 1-of-2 Type 1 object-synonym oracle (hop 1 bridge)
    obj_wins = 0
    obj_tot = 0
    for i, (a, b) in enumerate(OBJ_PAIRS):
        for q_w, f_w in [(a, b), (b, a)]:
            iq, if0 = w2i[q_w], w2i[f_w]
            ov_true = pop(bits, iq, if0)
            for j in range(len(OBJ_PAIRS)):
                if j == i:
                    continue
                for wd in OBJ_PAIRS[j]:
                    obj_tot += 1
                    if ov_true > pop(bits, iq, w2i[wd]):
                        obj_wins += 1

    row = {
        "label": label,
        "V": V,
        "M": M,
        "type2_place_1of3_pct": round(100.0 * pl_wins / max(1, pl_tot), 2),
        "type0_entity_1of3_pct": round(100.0 * ent_wins / max(1, ent_tot), 2),
        "type1_obj_1of2_pct": round(100.0 * obj_wins / max(1, obj_tot), 2),
        "place_pairs": per_pair,
    }
    if meta_path and meta_path.exists():
        meta = json.loads(meta_path.read_text())
        row["cb_unk_pct"] = meta.get("cb_unk_pct")
        row["val_unk_pct"] = meta.get("lm_val", {}).get("unk_pct")
        row["fwe_unk_pct"] = meta.get("cb_sources", {}).get("fineweb_edu", {}).get("unk_pct")
    if cb_json_path and cb_json_path.exists():
        cj = json.loads(cb_json_path.read_text())
        row["auroc"] = cj.get("syn_auroc_x10000", 0) / 10000.0
        row["strict_1of5"] = cj.get("syn_strict_x1000", 0) / 1000.0
        row["syn_ov"] = cj.get("syn_ov_x100", 0) / 100.0
        row["rnd_ov"] = cj.get("rnd_ov_x100", 0) / 100.0
        row["triples"] = f"{cj.get('triple_wins', 0)}/{cj.get('triples', 12)}"
        row["build_ms"] = cj.get("train_ms")
    return row


def main() -> None:
    specs = [
        ("old_v8k_38m",   Path("../concept-tm/data/cb_wide_m1024_w3_a0.bin"), Path("../concept-tm/data/vocab.txt"), None, None),
        ("v8k_120m_w3a0", Path("data/v8192/cb_120m_m1024.bin"),               Path("data/v8192/vocab.txt"),  Path("data/v8192/meta.json"),  Path("data/v8192/cb_120m.json")),
        ("v16k_120m_w3a0",Path("data/v16384/cb_120m_m1024.bin"),              Path("data/v16384/vocab.txt"), Path("data/v16384/meta.json"), Path("data/v16384/cb_120m.json")),
        ("v16k_120m_w0a1",Path("data/v16384/cb_120m_m1024_w0_a1.bin"),        Path("data/v16384/vocab.txt"), Path("data/v16384/meta.json"), Path("data/v16384/cb_120m_w0_a1.json")),
        ("v16k_120m_w1a1",Path("data/v16384/cb_120m_m1024_w1_a1.bin"),        Path("data/v16384/vocab.txt"), Path("data/v16384/meta.json"), Path("data/v16384/cb_120m_w1_a1.json")),
        ("v16k_120m_w3a1",Path("data/v16384/cb_120m_m1024_w3_a1.bin"),        Path("data/v16384/vocab.txt"), Path("data/v16384/meta.json"), Path("data/v16384/cb_120m_w3_a1.json")),
        ("v16k_ctx8k",    Path("data/v16384/cb_120m_ctx8k.bin"),              Path("data/v16384/vocab.txt"), Path("data/v16384/meta.json"), Path("data/v16384/cb_120m_ctx8k.json")),
        ("v16k_ctx4k",    Path("data/v16384/cb_120m_ctx4k.bin"),              Path("data/v16384/vocab.txt"), Path("data/v16384/meta.json"), Path("data/v16384/cb_120m_ctx4k.json")),
        ("v32k_120m_w3a0",Path("data/v32768/cb_120m_m1024.bin"),              Path("data/v32768/vocab.txt"), Path("data/v32768/meta.json"), Path("data/v32768/cb_120m.json")),
        ("v32k_ctx4k",    Path("data/v32768/cb_120m_ctx4k.bin"),              Path("data/v32768/vocab.txt"), Path("data/v32768/meta.json"), Path("data/v32768/cb_120m_ctx4k.json")),
    ]
    rows = []
    for label, cbp, vp, mp, cjp in specs:
        if not cbp.exists():
            print(f"[skip] missing {cbp}")
            continue
        r = eval_cb(label, cbp, vp, mp, cjp)
        rows.append(r)
        pp_str = " ".join(f"{k}:{v['ov']}({v['oracle_1of3_pct']:.0f}%)" for k, v in r["place_pairs"].items())
        print(f"[{label:14s}] V={r['V']:5d} unk_fwe={str(r.get('fwe_unk_pct', '14.7')):5s}% | "
              f"AUROC={r.get('auroc', 0):.4f} strict={r.get('strict_1of5', 0):.3f} syn/rnd={r.get('syn_ov', 0):.1f}/{r.get('rnd_ov', 0):.1f} | "
              f"T2_pl={r['type2_place_1of3_pct']:5.2f}% T0_ent={r['type0_entity_1of3_pct']:5.2f}% T1_obj={r['type1_obj_1of2_pct']:5.2f}% | {pp_str}")
    Path("results_cb_scale_vm.json").write_text(json.dumps(rows, indent=2))
    print("Saved -> results_cb_scale_vm.json")


if __name__ == "__main__":
    main()
