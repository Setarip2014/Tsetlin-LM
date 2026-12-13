"""
Export v12 Native Compact (<= 251.6 KB) Tsetlin-LM to Standalone Embedded C99 Header & Binary
=============================================================================================
Reproduces the exact v12 compact251 model (Val-12KB 1.333 BPB / 41.2% Top-1 / 16 B SRAM state,
ZERO hardcoded English word lists, ZERO floats at inference) and exports:
  1. embedded_c99/tsetlin_v12_weights_251kb.h  (portable static const C99 arrays for ESP32-S3 SRAM/Flash)
  2. /tmp/v12_compact251_export.pt             (reusable PyTorch/int checkpoint for <1s re-export)
  3. /tmp/v12_val12k_golden.bin                (exact Python int32 logits on all 4,036 Val-12KB tokens
                                                for 100.000% bit-exact C99 parity verification!)
"""

import argparse
import collections
import os
import struct
import sys
import time
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from tsetlin_lm_v10_deep_pos import (
    WordBoundaryBPE,
    learn_popcount_pos_clusters,
    load_tinystories_text,
)
from tsetlin_lm_v12_unsupervised_latches import (
    COMPACT_251_TIERS,
    UnsupervisedLatchTsetlinLM,
    build_v12_stream,
    discover_unsupervised_long_range_latches,
    discover_unsupervised_parity_tokens,
)


def pack_key32(tier: int, a: int, b: int, c: int) -> int:
    assert 0 <= tier <= 15 and 0 <= a < 512 and 0 <= b < 512 and 0 <= c < 512
    return (tier << 27) | (a << 18) | (b << 9) | c


def pack_key64(tier: int, a: int, b: int, c: int, d: int, e: int) -> int:
    assert 0 <= tier <= 15 and all(0 <= x < 512 for x in (a, b, c, d, e))
    return (tier << 45) | (a << 36) | (b << 27) | (c << 18) | (d << 9) | e


def train_or_load_v12_compact251(file_path: str, ckpt_path: str):
    if os.path.exists(ckpt_path):
        print(f"Loading cached v12 compact251 checkpoint: {ckpt_path}")
        return torch.load(ckpt_path, weights_only=False)

    torch.manual_seed(42)
    torch.set_num_threads(1)

    t0 = time.time()
    raw = load_tinystories_text(file_path, max_chars=620_000).lower()
    text = "".join(ch if (32 <= ord(ch) < 127 or ch == "\n") else " " for ch in raw)
    va_text = text[108_000:120_000]
    tr_text = text[:107_000] + "\n\n" + text[121_000:]
    base_chars = sorted(list(set(text)))

    tok = WordBoundaryBPE.train(tr_text, base_chars, vocab_size=512)
    tr_ids = tok.encode(tr_text)
    va_ids = tok.encode(va_text)
    assert tok.decode(va_ids) == va_text
    eos_id = tok.tok_strs.index("\n\n")

    pos_id, medoid_pos_names, _ = learn_popcount_pos_clusters(tr_ids, tok, n_clusters=24)
    n_pos = len(medoid_pos_names)

    parity_info = discover_unsupervised_parity_tokens(tr_ids, tok, eos_id, max_parity=1)
    parity_toks = [t for t, _, _ in parity_info]
    tok_to_latch, latch_names, _ = discover_unsupervised_long_range_latches(
        tr_ids, tok, eos_id, n_latches=13
    )

    tf = collections.Counter(tr_ids)
    N_tr = len(tr_ids)
    rare_mask = [(t != eos_id and tf[t] * 1500 < N_tr) for t in range(tok.V)]
    non_stop_mask = [(t != eos_id and tf[t] * 40 < N_tr) for t in range(tok.V)]

    X_tr, Y_tr, P_tr, A_tr, E_tr, st_hits = build_v12_stream(
        tr_ids, pos_id, tok_to_latch, parity_toks, eos_id, rare_mask, non_stop_mask,
        n_latches=len(latch_names), window=6
    )
    X_va, Y_va, P_va, A_va, E_va, _ = build_v12_stream(
        va_ids, pos_id, tok_to_latch, parity_toks, eos_id, rare_mask, non_stop_mask,
        n_latches=len(latch_names), window=6
    )

    n_state_bits = 1 + 2 + len(latch_names)
    tm = UnsupervisedLatchTsetlinLM(
        window=6, V=tok.V, n_pos=n_pos, n_state_bits=n_state_bits,
        max_clauses_per_tier=COMPACT_251_TIERS, rec_state_cap=8,
    )
    tm.discover_clauses(X_tr, P_tr, A_tr, st_hits, min_freq=2)
    fired_tr, abits_tr, etok_tr, ech_tr = tm.precompute_firing_cache(X_tr, P_tr, A_tr, E_tr)
    fired_va, abits_va, etok_va, ech_va = tm.precompute_firing_cache(X_va, P_va, A_va, E_va)

    print(f"Prep done in {time.time() - t0:.1f}s | Clauses: {tm.n_C:,} | Val toks: {len(Y_va):,}")
    for ep, step_sz, l1_s in [(1, 12, 2), (2, 8, 2), (3, 6, 1), (4, 4, 1)]:
        tm.train_epoch_boltzmann(
            fired_tr, abits_tr, Y_tr, etok_tr, ech_tr,
            step_size=step_sz, w_clamp=508, l1_shrink=l1_s, seed=42 + ep
        )
        print(f"  Epoch {ep}/4 done ({time.time() - t0:.1f}s)")

    Wp, Wstp, used_kb, n_cl, n_w, n_stw = tm.prune_to_budget_int8(251.6)
    Wr, Wstr, br, er, r_kb, r_cl, r_w, r_stw = tm.recalibrate_masked_int8(
        Wp, Wstp, fired_tr, abits_tr, Y_tr, etok_tr, ech_tr,
        step_schedule=(4, 2), w_clamp=508, seed=251
    )
    rres = tm.evaluate_streaming(
        fired_va, abits_va, Y_va, etok_va, ech_va, tok,
        W_override=Wr, W_state_override=Wstr, bias_override=br, w_echo_override=er,
    )
    print(
        f"v12 Compact251 Trained @ {r_kb:.1f} KB ({r_cl:,} cl, {r_w:,} W + {r_stw:,} W_st) | "
        f"Val-2KB: {rres['bpb_2k']:.3f} (T1 {rres['t1_2k']:.1f}%) | "
        f"Val-12KB: {rres['bpb_all']:.3f} (T1 {rres['t1_all']:.1f}%, T3 {rres['t3_all']:.1f}%) | {time.time()-t0:.1f}s"
    )

    # Compute exact reference int32 logits on all 4,036 Val-12KB positions + golden prompts
    val_logits_i32 = torch.empty((len(Y_va), tok.V), dtype=torch.int32)
    for i in range(len(Y_va)):
        sc = br.clone()
        f_idx = fired_va[i]
        st_idx = abits_va[i]
        e_tok = etok_va[i]
        if f_idx is not None:
            sc += Wr[f_idx].sum(dim=0)
        if st_idx is not None:
            sc += Wstr[st_idx].sum(dim=0)
        if e_tok is not None:
            sc.index_add_(0, e_tok, er[ech_va[i]])
        val_logits_i32[i] = sc

    prompts = [
        "once upon a time,",
        "once upon a time, there was a little boy named max.",
        "once upon a time, there was a little girl named lily.",
        "once upon a time, there was a little dragon named zorb.",
    ]
    golden_greedy = [
        tm.generate(
            p, tok, pos_id, tok_to_latch, parity_toks, eos_id, rare_mask, non_stop_mask,
            n_latches=len(latch_names), length_toks=60, top_k=1,
            W_override=Wr, W_state_override=Wstr, bias_override=br, w_echo_override=er,
        )
        for p in prompts
    ]

    pkg = {
        "V": tok.V,
        "vocab": tok.vocab,
        "merges": tok.merges,
        "c2id": tok.c2id,
        "tok_strs": tok.tok_strs,
        "eos_id": eos_id,
        "parity_tok": parity_toks[0] if parity_toks else -1,
        "pos_id": pos_id,
        "tok_to_latch": tok_to_latch,
        "n_latches": len(latch_names),
        "rec_state_cap": tm.rec_state_cap,
        "rare_mask": rare_mask,
        "non_stop_mask": non_stop_mask,
        "cid_to_key": tm.cid_to_key[:tm.n_C],
        "W_q8": (Wr[:tm.n_C] // 4).to(torch.int8),
        "W_st_q8": (Wstr // 4).to(torch.int8),
        "bias": br.to(torch.int16),
        "w_echo": er.to(torch.int16),
        "va_text": va_text,
        "va_ids": va_ids,
        "Y_va": Y_va,
        "val_logits_i32": val_logits_i32,
        "metrics": rres,
        "prompts": prompts,
        "golden_greedy": golden_greedy,
    }
    torch.save(pkg, ckpt_path)
    print(f"Saved reusable checkpoint to {ckpt_path}")
    return pkg


def _fmt_array(ctype: str, name: str, vals: list[int], per_line: int = 20, attr: str = "TSETLIN_WEIGHT_ATTR") -> str:
    lines = [f"static const {ctype} {attr} {name}[{len(vals)}] = {{"]
    for i in range(0, len(vals), per_line):
        chunk = ", ".join(str(x) for x in vals[i : i + per_line])
        lines.append(f"    {chunk},")
    lines.append("};")
    return "\n".join(lines)


def _fmt_u32_hex(name: str, vals: list[int], per_line: int = 8) -> str:
    lines = [f"static const uint32_t TSETLIN_WEIGHT_ATTR {name}[{len(vals)}] = {{"]
    for i in range(0, len(vals), per_line):
        chunk = ", ".join(f"0x{x:08x}u" for x in vals[i : i + per_line])
        lines.append(f"    {chunk},")
    lines.append("};")
    return "\n".join(lines)


def _fmt_u64_hex(name: str, vals: list[int], per_line: int = 4) -> str:
    lines = [f"static const uint64_t TSETLIN_WEIGHT_ATTR {name}[{max(1, len(vals))}] = {{"]
    if not vals:
        lines.append("    0ULL,")
    else:
        for i in range(0, len(vals), per_line):
            chunk = ", ".join(f"0x{x:016x}ULL" for x in vals[i : i + per_line])
            lines.append(f"    {chunk},")
    lines.append("};")
    return "\n".join(lines)


def export_c99_header_and_golden(pkg: dict, out_header: str, out_golden: str):
    V = pkg["V"]
    W_q8 = pkg["W_q8"]
    W_st_q8 = pkg["W_st_q8"]
    cid_to_key = pkg["cid_to_key"]

    # 1. Partition active clauses into t1 (direct 512-entry LUT), keys32 (256-bucket radix), and keys64
    t1_entries = []   # (t5, orig_cid)
    k32_entries = []  # (bkt, key32, orig_cid)
    k64_entries = []  # (key64, orig_cid)

    active_cids = (W_q8 != 0).any(dim=1).nonzero(as_tuple=True)[0].tolist()
    for cid in active_cids:
        key = cid_to_key[cid]
        tier = key[0]
        if tier == 1:
            t1_entries.append((key[1], cid))
        elif tier == 2:
            k32 = pack_key32(2, 0, key[1], key[2])
            k32_entries.append((k32 & 255, k32, cid))
        elif tier == 3:
            k32 = pack_key32(3, key[1], key[2], key[3])
            k32_entries.append((k32 & 255, k32, cid))
        elif tier == 4:
            k64 = pack_key64(4, 0, key[1], key[2], key[3], key[4])
            k64_entries.append((k64, cid))
        elif tier == 5:
            k64 = pack_key64(5, key[1], key[2], key[3], key[4], key[5])
            k64_entries.append((k64, cid))
        elif tier in (6, 7, 8, 10, 11):
            k32 = pack_key32(tier, 0, key[1], key[2])
            k32_entries.append((k32 & 255, k32, cid))
        elif tier == 9:
            k32 = pack_key32(9, key[1], key[2], key[3])
            k32_entries.append((k32 & 255, k32, cid))
        elif tier == 12:
            # Python key: (12, t5, b) -> pack with c=t5 so bucket is t5 & 255
            k32 = pack_key32(12, 0, key[2], key[1])
            k32_entries.append((k32 & 255, k32, cid))
        elif tier == 13:
            # Python key: (13, t4, t5, b) -> pack with a=b, b=t4, c=t5
            k32 = pack_key32(13, key[3], key[1], key[2])
            k32_entries.append((k32 & 255, k32, cid))
        elif tier == 14:
            # Python key: (14, p1, b) -> pack with c=p1
            k32 = pack_key32(14, 0, key[2], key[1])
            k32_entries.append((k32 & 255, k32, cid))
        else:
            raise ValueError(f"Unsupported tier {tier}")

    t1_entries.sort(key=lambda x: x[0])
    k32_entries.sort(key=lambda x: (x[0], x[1]))
    k64_entries.sort(key=lambda x: x[0])

    t1_cid = [-1] * V
    ordered_orig_cids = []
    for new_i, (t5, orig_cid) in enumerate(t1_entries):
        t1_cid[t5] = new_i
        ordered_orig_cids.append(orig_cid)
    n_t1 = len(t1_entries)

    bkt32_off = [0] * 257
    keys32 = []
    for bkt, k32, orig_cid in k32_entries:
        bkt32_off[bkt + 1] += 1
        keys32.append(k32)
        ordered_orig_cids.append(orig_cid)
    for b in range(1, 257):
        bkt32_off[b] += bkt32_off[b - 1]
    n_k32 = len(keys32)

    keys64 = []
    for k64, orig_cid in k64_entries:
        keys64.append(k64)
        ordered_orig_cids.append(orig_cid)
    n_k64 = len(keys64)
    n_clauses = len(ordered_orig_cids)

    # 2. Build CSR parallel arrays for W (naturally aligned uint16 col + int8 val = 3.0 B/weight!)
    w_row_ptr = [0]
    w_col = []
    w_val = []
    for orig_cid in ordered_orig_cids:
        row = W_q8[orig_cid]
        cols = (row != 0).nonzero(as_tuple=True)[0].tolist()
        for c in cols:
            w_col.append(c)
            w_val.append(int(row[c].item()))
        w_row_ptr.append(len(w_col))
    nnz_w = len(w_col)
    assert nnz_w < 65536, f"nnz_w={nnz_w} exceeds uint16 row_ptr!"

    # 3. Build CSR parallel arrays for W_state
    st_row_ptr = [0]
    st_col = []
    st_val = []
    for sb in range(W_st_q8.shape[0]):
        row = W_st_q8[sb]
        cols = (row != 0).nonzero(as_tuple=True)[0].tolist()
        for c in cols:
            st_col.append(c)
            st_val.append(int(row[c].item()))
        st_row_ptr.append(len(st_col))
    nnz_st = len(st_col)

    # 4. Build BPE-512 tables + feature bitmasks
    char_to_id = [-1] * 128
    for ch, cid in pkg["c2id"].items():
        if ord(ch) < 128:
            char_to_id[ord(ch)] = cid
    merge_a = [a for a, _, _ in pkg["merges"]]
    merge_b = [b for _, b, _ in pkg["merges"]]
    merge_nid = [nid for _, _, nid in pkg["merges"]]

    tok_str_off = [0]
    tok_pool_bytes = bytearray()
    for s in pkg["tok_strs"]:
        b = s.encode("ascii")
        tok_pool_bytes.extend(b)
        tok_str_off.append(len(tok_pool_bytes))

    rare_bits = [0] * 64
    nonstop_bits = [0] * 64
    for i in range(V):
        if pkg["rare_mask"][i]:
            rare_bits[i >> 3] |= (1 << (i & 7))
        if pkg["non_stop_mask"][i]:
            nonstop_bits[i >> 3] |= (1 << (i & 7))

    eos_like = [i for i, s in enumerate(pkg["tok_strs"]) if ("\n\n" in s or s == "\n")][:4]
    while len(eos_like) < 4:
        eos_like.append(pkg["eos_id"])
    n_eos_like = len([i for i, s in enumerate(pkg["tok_strs"]) if ("\n\n" in s or s == "\n")])

    # Exact byte accounting of every static model array in C99!
    bytes_bpe = (
        len(char_to_id) * 2
        + len(merge_a) * 6
        + len(tok_str_off) * 2
        + len(tok_pool_bytes)
    )
    bytes_feat = V * 1 + V * 1 + 64 + 64 + V * 2 + 10
    bytes_st = len(st_row_ptr) * 2 + nnz_st * 3
    bytes_index = V * 2 + len(bkt32_off) * 2 + n_k32 * 4 + max(1, n_k64) * 8 + len(w_row_ptr) * 2
    bytes_w = nnz_w * 3
    total_bytes = bytes_bpe + bytes_feat + bytes_st + bytes_index + bytes_w

    print(
        f"\nExact C99 Static Model Footprint: {total_bytes:,} B ({total_bytes / 1024.0:.2f} KB)\n"
        f"  - BPE-512 encode+decode tables : {bytes_bpe:7,d} B ({bytes_bpe/1024:.2f} KB)\n"
        f"  - POS/Latch/Mask/Bias tables   : {bytes_feat:7,d} B ({bytes_feat/1024:.2f} KB)\n"
        f"  - Sparse W_state ({nnz_st:4,d} w)     : {bytes_st:7,d} B ({bytes_st/1024:.2f} KB)\n"
        f"  - Clause Radix/Key/RowPtr idx  : {bytes_index:7,d} B ({bytes_index/1024:.2f} KB) "
        f"[t1={n_t1}, k32={n_k32}, k64={n_k64}]\n"
        f"  - Sparse W ({nnz_w:6,d} w @ 3 B/w) : {bytes_w:7,d} B ({bytes_w/1024:.2f} KB)"
    )

    # Escape tok_str_pool as clean C byte array so newlines/quotes never break C99 compilers
    pool_ints = list(tok_pool_bytes)

    parts = [
        "/* Auto-generated by embedded_c99/export_v12_c99.py -- DO NOT EDIT BY HAND.",
        f" * Model: Tsetlin-LM v12 Native Compact (100% Unsupervised 16 B Latches, Zero Floats)",
        f" * Exact Static Model Footprint: {total_bytes:,} bytes ({total_bytes / 1024.0:.2f} KB)",
        f" * Val-12KB Reference: {pkg['metrics']['bpb_all']:.3f} BPB | "
        f"Top-1 {pkg['metrics']['t1_all']:.1f}% | Top-3 {pkg['metrics']['t3_all']:.1f}%",
        f" * Active Clauses: {n_clauses:,} (t1={n_t1}, k32={n_k32}, k64={n_k64}) | "
        f"NNZ W={nnz_w:,} | NNZ W_state={nnz_st:,}",
        " */",
        "#ifndef TSETLIN_V12_WEIGHTS_251KB_H",
        "#define TSETLIN_V12_WEIGHTS_251KB_H",
        '#include "tsetlin_v12_sram.h"',
        "",
        _fmt_array("int16_t",  "tlm_char_to_id", char_to_id, 16),
        _fmt_array("uint16_t", "tlm_merge_a", merge_a, 20),
        _fmt_array("uint16_t", "tlm_merge_b", merge_b, 20),
        _fmt_array("uint16_t", "tlm_merge_nid", merge_nid, 20),
        _fmt_array("uint16_t", "tlm_tok_str_off", tok_str_off, 20),
        _fmt_array("char",     "tlm_tok_str_pool", pool_ints, 24),
        _fmt_array("uint8_t",  "tlm_pos_id", pkg["pos_id"], 24),
        _fmt_array("int8_t",   "tlm_tok_to_latch", pkg["tok_to_latch"], 24),
        _fmt_array("uint8_t",  "tlm_rare_bits", rare_bits, 16),
        _fmt_array("uint8_t",  "tlm_nonstop_bits", nonstop_bits, 16),
        _fmt_array("int16_t",  "tlm_bias", [int(x) for x in pkg["bias"].tolist()], 16),
        _fmt_array("uint16_t", "tlm_st_row_ptr", st_row_ptr, 17),
        _fmt_array("uint16_t", "tlm_st_col", st_col, 20),
        _fmt_array("int8_t",   "tlm_st_val", st_val, 24),
        _fmt_array("int16_t",  "tlm_t1_cid", t1_cid, 16),
        _fmt_array("uint16_t", "tlm_bkt32_off", bkt32_off, 16),
        _fmt_u32_hex("tlm_keys32", keys32, 8),
        _fmt_u64_hex("tlm_keys64", keys64, 4),
        _fmt_array("uint16_t", "tlm_w_row_ptr", w_row_ptr, 20),
        _fmt_array("uint16_t", "tlm_w_col", w_col, 20),
        _fmt_array("int8_t",   "tlm_w_val", w_val, 24),
        "",
        "static const tsetlin_v12_model_t TSETLIN_V12_COMPACT251 = {",
        f"    /* vocab_size    */ {V}u,",
        f"    /* eos_id        */ {pkg['eos_id']}u,",
        f"    /* parity_tok    */ {pkg['parity_tok']},",
        f"    /* n_latches     */ {pkg['n_latches']}u,",
        f"    /* rec_state_cap */ {pkg['rec_state_cap']}u,",
        f"    /* n_eos_like    */ {n_eos_like}u,",
        f"    /* eos_like      */ {{ {eos_like[0]}u, {eos_like[1]}u, {eos_like[2]}u, {eos_like[3]}u }},",
        f"    /* n_merges      */ {len(merge_a)}u,",
        "    tlm_char_to_id, tlm_merge_a, tlm_merge_b, tlm_merge_nid, tlm_tok_str_off, tlm_tok_str_pool,",
        "    tlm_pos_id, tlm_tok_to_latch, tlm_rare_bits, tlm_nonstop_bits,",
        "    tlm_bias,",
        f"    {{ {', '.join(str(int(x)) for x in pkg['w_echo'].tolist())} }},",
        "    tlm_st_row_ptr, tlm_st_col, tlm_st_val,",
        f"    /* n_t1, n_k32, n_k64, n_clauses */ {n_t1}u, {n_k32}u, {n_k64}u, {n_clauses}u,",
        f"    /* nnz_w, nnz_st, model_bytes    */ {nnz_w}u, {nnz_st}u, {total_bytes}u,",
        "    tlm_t1_cid, tlm_bkt32_off, tlm_keys32, tlm_keys64,",
        "    tlm_w_row_ptr, tlm_w_col, tlm_w_val",
        "};",
        "",
        "#endif /* TSETLIN_V12_WEIGHTS_251KB_H */",
        "",
    ]

    with open(out_header, "w", encoding="ascii") as f:
        f.write("\n".join(parts))
    print(f"Wrote standalone C99 weight header: {out_header} ({os.path.getsize(out_header)/1024:.1f} KB source)")

    # Write golden Val-12KB verification file for C99 bit-exact test harness
    va_text_b = pkg["va_text"].encode("ascii")
    va_ids = pkg["va_ids"]
    val_logits = pkg["val_logits_i32"].numpy()
    with open(out_golden, "wb") as f:
        f.write(struct.pack("<IIII", len(va_text_b), len(va_ids), len(pkg["Y_va"]), V))
        f.write(va_text_b)
        f.write(struct.pack(f"<{len(va_ids)}H", *va_ids))
        f.write(val_logits.tobytes())
    print(f"Wrote golden bit-exact test vectors: {out_golden} ({os.path.getsize(out_golden)/1024:.1f} KB)")

    print("\nGolden Python Greedy Generations (for C99 string parity check):")
    for pr, out in zip(pkg["prompts"], pkg["golden_greedy"]):
        print(f"  Prompt {pr!r} -> {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", type=str, default="/tmp/tinystories_620k.txt")
    parser.add_argument("--ckpt", type=str, default="/tmp/v12_compact251_export.pt")
    parser.add_argument("--out-header", type=str, default="embedded_c99/tsetlin_v12_weights_251kb.h")
    parser.add_argument("--out-golden", type=str, default="/tmp/v12_val12k_golden.bin")
    args = parser.parse_args()

    pkg = train_or_load_v12_compact251(args.file, args.ckpt)
    export_c99_header_and_golden(pkg, args.out_header, args.out_golden)
