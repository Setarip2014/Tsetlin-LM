"""
v19 Multi-Hot Distributed Bit-Codes + Error-Driven Concept Splitting Tsetlin-LM (V = 8,192).

100% pure-boolean / pure-integer Tsetlin-LM (ZERO floats at inference, ZERO backpropagation,
ZERO hardcoded English dictionaries), accelerated by pure-C99 integer kernels
(tsetlin_v19_multihot_kernel.c).

Tests the two core scaling mechanisms directly apples-to-apples against v15/v16 on 10.9 MB WT2
and 50.0 MB WikiText-103 (exact same Word-Boundary BPE-8192 & held-out Val-100KB = 100,000 raw B):

  Mechanism 1 — Multi-Hot Distributed Bit-Codes (Pass 1):
    - Replaces single hard 1-of-256 context lookups with K=8 simultaneous unsupervised attribute
      bits out of 256 per word (64 KB total):
        [2 left-syntax 0..63 | 2 right-syntax 64..127 | 4 semantic-prototype 128..255]
    - Adds compact positional multi-hot bit-banks across t-1 (8b), t-2 (8b), t-3 (4 sem b) =
      20 active distributed attributes/tok in only 640 rows (ZERO clause explosion!) for BOTH
      Stage 1 (256 concepts) and Stage 2 (ragged words-in-class).
    - Replaces hard 1-of-56 topic clusters with a 128-bit Multi-Hot Rolling Document Vector
      (top-6 concurrent semantic prototype bits over the last 96 tokens + 3 parity + 2 line pos).

  Mechanism 2 — Error-Driven Concept Splitting via Frozen Pass-1 Boltzmann Surprise (Pass 2):
    - Freezes Pass 1 and computes exact pure-integer Boltzmann surprise (centi-bits via
      LOG2_Q16_LUT) on every training transition.
    - Recruits compositional multi-hot bit-conjunctions (b[t-2] & b[t-1], b[t-3] & b[t-1]) and
      context-conditioned lexical/concept splits (t1 & doc_top, t1 & b_sem[t-2], c1 & doc_top,
      high-surprise 4-grams) STRICTLY ranked by cumulative Pass-1 Boltzmann surprise mass!
    - Trains Pass 2 exclusively on top of FROZEN Pass-1 int8 logits (local top-down credit
      assignment without backprop!), then performs unified global magnitude-first int8 pruning +
      1-epoch Joint Sparse Masked Recalibration at matched 4.0 / 8.0 / 16.0 MB budgets (billing
      all 64 KB multi-hot bit-code & lookup tables strictly inside the byte cap!).
"""

import argparse
import ctypes
import math
import os
import subprocess
import time
import numpy as np
import torch
import torch.nn.functional as F

from wt_bpe8192 import get_wikitext2_bpe8192, get_wikitext103_50m_bpe8192
from tsetlin_lm_v15_factorized import (
    EXP_LUT_SCALE,
    EXP_LUT_LEN,
    EXP_LUT_NP,
    POPCNT_U8,
    popcount_kmedoids_fast,
    build_v15_concept_hierarchy,
    compute_stage1_tier_keys,
    build_stage1_tables,
    compute_stage2_base_tiers,
    build_stage2_tables,
    compute_exact_chain_rule_bpb,
)

# Pure-integer Boltzmann surprise lookup: -100 * log2(p_q16 / 65536), clamped to [0..1600] centi-bits
LOG2_Q16_LUT = np.zeros(65537, dtype=np.uint16)
LOG2_Q16_LUT[0] = 1600
for _q in range(1, 65537):
    LOG2_Q16_LUT[_q] = min(1600, max(0, int(round(-100.0 * math.log2(_q / 65536.0)))))

KERNEL_C = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tsetlin_v19_multihot_kernel.c")
KERNEL_SO = "/tmp/libtsetlin_v19.so"


def load_v19_kernel():
    if (not os.path.exists(KERNEL_SO)) or (os.path.getmtime(KERNEL_C) > os.path.getmtime(KERNEL_SO)):
        subprocess.run(
            ["gcc", "-O3", "-march=native", "-Wall", "-Wextra", "-Werror",
             "-shared", "-fPIC", "-o", KERNEL_SO, KERNEL_C],
            check=True,
        )
    lib = ctypes.CDLL(KERNEL_SO)

    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_i16_p = ctypes.POINTER(ctypes.c_int16)
    c_i8_p  = ctypes.POINTER(ctypes.c_int8)
    c_u64_p = ctypes.POINTER(ctypes.c_uint64)
    c_u32_p = ctypes.POINTER(ctypes.c_uint32)
    c_u16_p = ctypes.POINTER(ctypes.c_uint16)
    c_u8_p  = ctypes.POINTER(ctypes.c_uint8)

    lib.apply_l1_shrink_i16.argtypes = [c_i16_p, ctypes.c_uint64, ctypes.c_int32]
    lib.quantize_i16_to_i8.argtypes = [c_i16_p, c_i8_p, ctypes.c_uint64]
    lib.build_hash_table_c.argtypes = [ctypes.c_int32, c_u64_p, c_u32_p, c_u64_p, c_u32_p, ctypes.c_uint64]

    lib.extract_v19_multihot_state_and_cache.argtypes = [
        ctypes.c_int32, ctypes.c_int32,
        c_u16_p, c_u8_p, c_u8_p, c_u8_p, c_u8_p, c_u8_p, c_u16_p, c_u8_p, ctypes.c_uint16,
        c_u8_p, c_u8_p, c_u8_p, c_u8_p, c_u16_p, c_u8_p, c_u8_p,
    ]
    lib.train_epoch_v19_pass1.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        c_u32_p, c_u16_p, c_u8_p, c_u8_p, c_u8_p, c_u16_p,
        c_u32_p, c_u8_p, c_u32_p, c_u8_p, c_u64_p,
        c_u8_p, c_u8_p, c_u16_p, c_u8_p, c_u8_p,
        c_i32_p, ctypes.c_int32,
        c_i16_p, c_i16_p, c_i16_p, c_i32_p, c_i32_p, c_i32_p,
        c_i16_p, c_i16_p, c_i16_p, c_i32_p, c_i32_p, c_i32_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_uint64,
    ]
    lib.audit_v19_pass1_surprise.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        c_u16_p, c_u8_p, c_u8_p, c_u8_p, c_u16_p,
        c_u32_p, c_u8_p, c_u32_p, c_u8_p, c_u64_p,
        c_u8_p, c_u8_p, c_u16_p, c_u8_p, c_u8_p,
        c_i32_p, ctypes.c_int32, c_u16_p,
        c_i8_p, c_i8_p, c_i8_p, c_i32_p, c_i32_p,
        c_i8_p, c_i8_p, c_i8_p, c_i32_p, c_i32_p,
        c_u16_p, c_u16_p,
    ]
    lib.train_epoch_v19_pass2_residual.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        c_u32_p, c_u16_p, c_u8_p, c_u8_p, c_u8_p, c_u16_p,
        c_u32_p, c_u8_p, c_u32_p, c_u8_p, c_u64_p,
        c_u32_p, c_u8_p, c_u32_p, c_u8_p, c_u64_p,
        c_u8_p, c_u8_p, c_u16_p, c_u8_p, c_u8_p,
        c_i32_p, ctypes.c_int32,
        c_i8_p, c_i8_p, c_i8_p, c_i32_p, c_i32_p,
        c_i8_p, c_i8_p, c_i8_p, c_i32_p, c_i32_p,
        c_i16_p, c_i16_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_uint64,
    ]
    lib.recalib_epoch_v19_sparse.argtypes = [
        ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        c_u32_p, c_u16_p, c_u8_p, c_u8_p, c_u8_p, c_u16_p,
        c_u32_p, c_u8_p, c_u32_p, c_u8_p, c_u32_p, c_u8_p, c_u32_p, c_u8_p,
        c_u8_p, c_u8_p, c_u16_p, c_u8_p, c_u8_p,
        c_i32_p, ctypes.c_int32,
        c_u32_p, c_u8_p, c_i16_p,
        c_u32_p, c_u8_p, c_i16_p,
        c_u32_p, c_u8_p, c_i16_p,
        c_u32_p, c_u8_p, c_i16_p,
        c_i32_p, c_i32_p, c_i32_p,
        c_u32_p, c_u8_p, c_i16_p,
        c_u32_p, c_u8_p, c_i16_p,
        c_u32_p, c_u8_p, c_i16_p,
        c_u32_p, c_u8_p, c_i16_p,
        c_i32_p, c_i32_p, c_i32_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_uint64,
    ]
    lib.eval_v19_int8.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32,
        c_u16_p, c_u8_p, c_u8_p, c_u8_p, c_u16_p, c_u16_p,
        c_u32_p, c_u8_p, c_u32_p, c_u8_p, c_u64_p, c_u8_p, c_u64_p, c_u32_p, ctypes.c_uint64,
        c_u32_p, c_u8_p, c_u32_p, c_u8_p, c_u64_p, c_u8_p, c_u64_p, c_u32_p, ctypes.c_uint64,
        c_u8_p, c_u8_p, c_u16_p, c_u8_p, c_u8_p,
        c_i32_p, ctypes.c_int32,
        c_i8_p, c_i8_p, c_i8_p, c_i8_p, c_i8_p, c_u64_p, c_i8_p, c_i8_p, c_i8_p, c_u64_p,
        c_u32_p, c_u8_p, c_i8_p,
        c_u32_p, c_u8_p, c_i8_p,
        c_u32_p, c_u8_p, c_i8_p,
        c_u32_p, c_u8_p, c_i8_p,
        c_u32_p, c_u8_p, c_i8_p,
        c_u32_p, c_u8_p, c_i8_p,
        c_u32_p, c_u8_p, c_i8_p,
        c_u32_p, c_u8_p, c_i8_p,
        c_i32_p, c_i32_p, c_i32_p, c_i32_p,
        c_i32_p, c_i32_p, c_u32_p, c_i32_p, c_i32_p, c_u64_p,
    ]
    lib.accum_surprise_bitpairs_c.argtypes = [
        ctypes.c_int32, c_u16_p, c_u8_p, c_u16_p, ctypes.c_uint16, ctypes.c_int32, c_u64_p, c_u32_p,
    ]
    lib.map_bitpairs_to_cids_c.argtypes = [
        ctypes.c_int32, ctypes.c_int32, c_u16_p, c_u8_p, ctypes.c_int32, c_u32_p, c_u32_p, c_u8_p,
    ]
    return lib


def _ptr(arr, ctype):
    if arr is None:
        return ctypes.POINTER(ctype)()
    return arr.ctypes.data_as(ctypes.POINTER(ctype))


def build_ht(lib, keys: np.ndarray):
    n = len(keys)
    ht_size = 1
    while ht_size < max(16, int(n * 2.6)):
        ht_size <<= 1
    ht_keys = np.zeros(ht_size, dtype=np.uint64)
    ht_vals = np.zeros(ht_size, dtype=np.uint32)
    vals = np.arange(n, dtype=np.uint32)
    lib.build_hash_table_c(
        n,
        _ptr(keys, ctypes.c_uint64), _ptr(vals, ctypes.c_uint32),
        _ptr(ht_keys, ctypes.c_uint64), _ptr(ht_vals, ctypes.c_uint32),
        ctypes.c_uint64(ht_size),
    )
    return ht_keys, ht_vals, np.uint64(ht_size - 1)


# ======================================================================================
# 1. UNSUPERVISED MULTI-HOT DISTRIBUTED BIT-CODES (K = 8 / 256 PER WORD = 64 KB TOTAL!)
# ======================================================================================

def build_v19_multihot_codes(train_ids: np.ndarray, V: int, vocab: list[str], verbose: bool = True):
    """
    100% unsupervised pure-integer Multi-Hot Distributed Bit-Codes (ZERO floats, ZERO word lists!):
      For every word w in 0..V-1, produces 8 simultaneous attribute bit indices in [0..255]:
        - slots 0..1 (0..63)    : top-2 left-neighbor ±1 syntax PMI anchors
        - slots 2..3 (64..127)  : top-2 right-neighbor ±1 syntax PMI anchors
        - slots 4..7 (128..255) : top-4 distributed semantic-prototype bits (128 Popcount-merged
                                  semantic clusters over ±2..±10 content co-occurrences!)
    """
    t0 = time.time()
    N = len(train_ids)
    tf = np.bincount(train_ids, minlength=V).astype(np.int64)
    rank = np.argsort(-tf)

    # --- A. Left & Right ±1 Syntax PMI (64 anchors each) ---
    syn_anchors = rank[:64]
    syn_map = np.full(V, -1, dtype=np.int32)
    syn_map[syn_anchors] = np.arange(64, dtype=np.int32)
    syn_tf = np.maximum(tf[syn_anchors], 1)

    a_l = syn_map[train_ids[:-1]]
    ml = a_l >= 0
    cooc_l = np.bincount(train_ids[1:][ml].astype(np.int64) * 64 + a_l[ml], minlength=V * 64).reshape(V, 64)

    a_r = syn_map[train_ids[1:]]
    mr = a_r >= 0
    cooc_r = np.bincount(train_ids[:-1][mr].astype(np.int64) * 64 + a_r[mr], minlength=V * 64).reshape(V, 64)

    # Pure-integer smoothed PMI score: (cooc * N * 16) // ((tf + 8) * (anchor_tf + 16))
    tf_s = (tf[:, None] + 8)
    pmi_l = (cooc_l * (N * 16)) // (tf_s * (syn_tf[None, :] + 16))
    pmi_l[cooc_l < 2] = 0
    pmi_r = (cooc_r * (N * 16)) // (tf_s * (syn_tf[None, :] + 16))
    pmi_r[cooc_r < 2] = 0

    # Top-2 left-syntax & top-2 right-syntax bits per word (fallback to top raw cooc if rare)
    top2_l = np.argsort(-pmi_l, axis=1)[:, :2]
    top2_r = np.argsort(-pmi_r, axis=1)[:, :2]
    # Ensure rare words with <2 PMI hits still get crisp fallback syntax bits from raw cooc
    raw_l = np.argsort(-cooc_l, axis=1)[:, :2]
    raw_r = np.argsort(-cooc_r, axis=1)[:, :2]
    for k in range(2):
        zero_l = pmi_l[np.arange(V), top2_l[:, k]] == 0
        top2_l[zero_l, k] = raw_l[zero_l, k]
        zero_r = pmi_r[np.arange(V), top2_r[:, k]] == 0
        top2_r[zero_r, k] = raw_r[zero_r, k]

    # --- B. 128 Unsupervised Semantic Prototypes -> Top-4 Multi-Hot Semantic Bits/Word ---
    cand_sem = [int(t) for t in rank[96:] if len(vocab[int(t)].strip()) >= 3][:128]
    sem_anchors = np.array(cand_sem, dtype=np.int64)
    sem_map = np.full(V, -1, dtype=np.int32)
    sem_map[sem_anchors] = np.arange(len(sem_anchors), dtype=np.int32)
    sem_tf = np.maximum(tf[sem_anchors], 1)

    cooc_sem = np.zeros((V, 128), dtype=np.int64)
    for d in range(2, 9):
        af = sem_map[train_ids[d:]]
        mf = af >= 0
        cooc_sem += np.bincount(train_ids[:-d][mf].astype(np.int64) * 128 + af[mf], minlength=V * 128).reshape(V, 128)
        ab = sem_map[train_ids[:-d]]
        mb = ab >= 0
        cooc_sem += np.bincount(train_ids[d:][mb].astype(np.int64) * 128 + ab[mb], minlength=V * 128).reshape(V, 128)

    sem_bits = (cooc_sem * (N * 4) > (tf[:, None] * sem_tf[None, :]) * (14 * 5)) & (cooc_sem >= 3)
    sem_u8 = np.packbits(sem_bits.astype(np.uint8), axis=1)

    glue_set = set(int(x) for x in rank[:32])
    is_glue = np.array(
        [1 if ((t in glue_set) or (len(vocab[t].strip()) < 3)) else 0 for t in range(V)],
        dtype=np.uint8,
    )
    content_idx = np.array([t for t in range(V) if is_glue[t] == 0 and tf[t] >= 2], dtype=np.int32)

    proto_tok = np.full(V, -1, dtype=np.int32)
    proto_lbl = popcount_kmedoids_fast(sem_u8[content_idx], tf[content_idx], n_clusters=128, n_iters=6)
    proto_tok[content_idx] = proto_lbl

    # Compute pure-integer ±2..±10 co-occurrence of EVERY word against all 128 semantic prototypes!
    proto_tf = np.zeros(128, dtype=np.int64)
    for p in range(128):
        proto_tf[p] = max(1, int(tf[proto_tok == p].sum()))

    seq_p = proto_tok[train_ids]
    cooc_p = np.zeros((V, 128), dtype=np.int64)
    for d in range(2, 11):
        pf = seq_p[d:]
        mf = pf >= 0
        cooc_p += np.bincount(train_ids[:-d][mf].astype(np.int64) * 128 + pf[mf], minlength=V * 128).reshape(V, 128)
        pb = seq_p[:-d]
        mb = pb >= 0
        cooc_p += np.bincount(train_ids[d:][mb].astype(np.int64) * 128 + pb[mb], minlength=V * 128).reshape(V, 128)

    # Pure-integer smoothed PMI lift against all 128 semantic prototypes (18 windows per token)
    pmi_p = (cooc_p * (N * 8)) // ((tf[:, None] + 12) * (proto_tf[None, :] + 32))
    pmi_p[cooc_p < 2] = 0
    top4_p = np.argsort(-pmi_p, axis=1)[:, :4]
    raw_p = np.argsort(-cooc_p, axis=1)[:, :4]
    for k in range(4):
        zp = pmi_p[np.arange(V), top4_p[:, k]] == 0
        top4_p[zp, k] = raw_p[zp, k]

    # Always include each content word's own prototype as bit slot 4 if not already present (clean self-anchor!)
    for w in content_idx:
        own = int(proto_tok[w])
        row = top4_p[w]
        if own not in row:
            row[3] = own

    mh_bits = np.empty((V, 8), dtype=np.uint8)
    mh_bits[:, 0:2] = top2_l.astype(np.uint8)
    mh_bits[:, 2:4] = (top2_r + 64).astype(np.uint8)
    mh_bits[:, 4:8] = (top4_p + 128).astype(np.uint8)

    # Build human-readable prototype labels for inspection (top-2 frequent words per prototype)
    proto_names = []
    for p in range(128):
        mems = np.where(proto_tok == p)[0]
        if len(mems) > 0:
            mems = mems[np.argsort(-tf[mems])]
            proto_names.append("/".join(vocab[int(x)].strip() for x in mems[:2]))
        else:
            proto_names.append(f"p{p}")

    if verbose:
        print(f"  Multi-Hot Bit-Codes (K=8/256, 64.0 KB) built in {time.time() - t0:.1f}s (128 unsupervised semantic prototypes)")
        v2i = {vocab[i].strip(): i for i in range(V) if vocab[i].startswith(" ")}
        for probe_w in ("British", "May", "album", "war", "river", "1998"):
            if probe_w in v2i:
                wi = v2i[probe_w]
                b = mh_bits[wi]
                ls = [vocab[int(syn_anchors[b[0]])].strip(), vocab[int(syn_anchors[b[1]])].strip()]
                rs = [vocab[int(syn_anchors[b[2] - 64])].strip(), vocab[int(syn_anchors[b[3] - 64])].strip()]
                ss = [proto_names[int(b[k] - 128)] for k in range(4, 8)]
                print(f"    MH[{probe_w:8s}] -> L_syn={ls} | R_syn={rs} | Sem4={ss}")

    return mh_bits, is_glue, proto_names


# ======================================================================================
# 2. ERROR-DRIVEN SURPRISE-WEIGHTED CONCEPT & BIT-CONJUNCTION SPLITTING (PASS 2!)
# ======================================================================================

def _select_by_surprise_mass(keys: np.ndarray, valid: np.ndarray, surp: np.ndarray,
                             surp_thresh: int, min_hits: int, max_keep: int):
    """
    Pure-integer Error-Driven Recruitment: rank candidate split keys STRICTLY by cumulative
    Pass-1 Boltzmann surprise mass (`sum surp(t)` over failures with `surp >= surp_thresh`)!
    """
    m = valid & (surp >= surp_thresh)
    k_sub = keys[m]
    s_sub = surp[m].astype(np.uint64)
    if len(k_sub) == 0:
        return np.zeros(0, dtype=np.uint64), np.zeros(0, dtype=np.int64)
    ord_k = np.argsort(k_sub, kind="mergesort")
    ks = k_sub[ord_k]
    ss = s_sub[ord_k]
    # Segment unique keys cleanly in pure integer numpy
    is_new = np.empty(len(ks), dtype=bool)
    is_new[0] = True
    is_new[1:] = ks[1:] != ks[:-1]
    starts = np.where(is_new)[0]
    uk = ks[starts]
    uhits = np.diff(np.append(starts, len(ks)))
    umass = np.add.reduceat(ss, starts)

    keep = uhits >= min_hits
    uk, uhits, umass = uk[keep], uhits[keep], umass[keep]
    if len(uk) > max_keep:
        top = np.argpartition(-umass, max_keep)[:max_keep]
        uk, uhits = uk[top], uhits[top]
    return uk, uhits.astype(np.int64)


def build_v19_pass2_error_splits(
    lib,
    tr_ids: np.ndarray, va_ids: np.ndarray,
    mh_bits: np.ndarray, tok_to_cls: np.ndarray, cls_sizes: np.ndarray,
    tr_doc_top: np.ndarray, va_doc_top: np.ndarray,
    surp1: np.ndarray, surp2: np.ndarray,
    scale_mult: int = 1, verbose: bool = True,
):
    """
    Recruits Pass-2 Error-Driven Splits strictly on Pass-1 high-surprise failures:
      Stage-1 splits (K_p2c_max = 16):
        - (b[t-2] & b[t-1]) multi-hot bit-pair conjunctions (top 16,384*m by surprise mass!)
        - (b[t-3] & b[t-1]) skip multi-hot bit-pair conjunctions (top 10,240*m by surprise mass!)
        - (t1 & doc_top0), (t1 & doc_top1) ambiguous-word × multi-hot doc topic splits
        - (t1 & b_sem0[t-2]), (t1 & b_sem0[t-3]) token × prior multi-hot semantic bit splits
        - (c1 & doc_top0) coarse Pass-1 concept × multi-hot doc topic splits
        - (t4, t3, t2, t1) high-surprise 4-grams
      Stage-2 splits (K_p2w_max = 8, indexed by base_key | c):
        - (t1 & doc_top0 | c), (t1 & doc_top1 | c)
        - (t1 & b_sem0[t-2] | c), (t2 & t1 & doc_top0 | c)
        - (b_sem0[t-2] & b_sem0[t-1] | c), (t4, t3, t2, t1 | c)
    """
    t0 = time.time()
    m = scale_mult
    N_tr, N_va = len(tr_ids), len(va_ids)
    s1_th = 220  # >= 2.20 bits Stage-1 surprise
    s2_th = 160  # >= 1.60 bits Stage-2 surprise

    # --- A. Stage-1 Multi-Hot Bit-Pair Conjunctions via fast C99 accumulator ---
    mass2 = np.zeros(65536, dtype=np.uint64)
    hits2 = np.zeros(65536, dtype=np.uint32)
    lib.accum_surprise_bitpairs_c(
        N_tr, _ptr(tr_ids, ctypes.c_uint16), _ptr(mh_bits, ctypes.c_uint8),
        _ptr(surp1, ctypes.c_uint16), ctypes.c_uint16(s1_th), 2,
        _ptr(mass2, ctypes.c_uint64), _ptr(hits2, ctypes.c_uint32),
    )
    mass3 = np.zeros(65536, dtype=np.uint64)
    hits3 = np.zeros(65536, dtype=np.uint32)
    lib.accum_surprise_bitpairs_c(
        N_tr, _ptr(tr_ids, ctypes.c_uint16), _ptr(mh_bits, ctypes.c_uint8),
        _ptr(surp1, ctypes.c_uint16), ctypes.c_uint16(s1_th), 3,
        _ptr(mass3, ctypes.c_uint64), _ptr(hits3, ctypes.c_uint32),
    )

    def _pick_pairs(mass_arr, hits_arr, min_h, max_k, tag_hi):
        ok = np.where(hits_arr >= min_h)[0]
        if len(ok) > max_k:
            top = np.argpartition(-mass_arr[ok], max_k)[:max_k]
            ok = ok[top]
        ok = np.sort(ok)
        keys = (np.uint64(tag_hi) << np.uint64(56)) | ok.astype(np.uint64)
        return ok.astype(np.uint32), keys, hits_arr[ok].astype(np.int64)

    p2_idx2, p2_k2, p2_h2 = _pick_pairs(mass2, hits2, 12, 8192 * m, 21)
    p2_idx3, p2_k3, p2_h3 = _pick_pairs(mass3, hits3, 12, 4096 * m, 22)

    # --- B. Stage-1 Context-Conditioned Error-Driven Splits ---
    def _s1_ctx_tiers(ids_arr, doc_top):
        L = len(ids_arr)
        u = ids_arr.astype(np.uint64)
        c = tok_to_cls[ids_arr].astype(np.uint64)
        bs0 = (mh_bits[ids_arr, 4] - 128).astype(np.uint64)  # top semantic bit 0..127
        dt0 = doc_top[:, 0].astype(np.uint64)
        dt1 = doc_top[:, 1].astype(np.uint64)

        def sh(arr, k):
            out = np.zeros(L, dtype=np.uint64); out[k:] = arr[:-k]; return out

        t1, t2, t3, t4 = sh(u, 1), sh(u, 2), sh(u, 3), sh(u, 4)
        c1 = sh(c, 1)
        s2, s3 = sh(bs0, 2), sh(bs0, 3)

        v1 = np.ones(L, dtype=bool); v1[:1] = False
        v2 = np.ones(L, dtype=bool); v2[:2] = False
        v3 = np.ones(L, dtype=bool); v3[:3] = False
        v4 = np.ones(L, dtype=bool); v4[:4] = False
        vd0 = v1 & (dt0 < 128)
        vd1 = v1 & (dt1 < 128)
        return [
            ((np.uint64(23) << 56) | (dt0 << 13) | t1,                           vd0, 10, 14000 * m),
            ((np.uint64(24) << 56) | (dt1 << 13) | t1,                           vd1, 12,  8000 * m),
            ((np.uint64(25) << 56) | (s2  << 13) | t1,                           v2,  10, 14000 * m),
            ((np.uint64(26) << 56) | (s3  << 13) | t1,                           v3,  12,  8000 * m),
            ((np.uint64(27) << 56) | (dt0 << 8)  | c1,                           vd0, 12,  8000 * m),
            ((np.uint64(28) << 56) | (t4 << 39) | (t3 << 26) | (t2 << 13) | t1,  v4,   6, 12000 * m),
        ]

    tr_s1_ctx = _s1_ctx_tiers(tr_ids, tr_doc_top)
    va_s1_ctx = _s1_ctx_tiers(va_ids, va_doc_top)

    kept_k = [p2_k2, p2_k3]
    kept_h = [p2_h2, p2_h3]
    for keys, valid, min_h, max_k in tr_s1_ctx:
        uk, uh = _select_by_surprise_mass(keys, valid, surp1, s1_th, min_h, max_k)
        kept_k.append(uk)
        kept_h.append(uh)

    all_k = np.concatenate(kept_k)
    all_h = np.concatenate(kept_h)
    ord_k = np.argsort(all_k)
    p2c_keys = all_k[ord_k]
    p2c_hits = all_h[ord_k]
    n_C_p2c = len(p2c_keys)

    pair2_cid = np.full(65536, 0xFFFFFFFF, dtype=np.uint32)
    if len(p2_idx2) > 0:
        pos2 = np.searchsorted(p2c_keys, p2_k2)
        pair2_cid[p2_idx2] = pos2.astype(np.uint32)
    pair3_cid = np.full(65536, 0xFFFFFFFF, dtype=np.uint32)
    if len(p2_idx3) > 0:
        pos3 = np.searchsorted(p2c_keys, p2_k3)
        pair3_cid[p2_idx3] = pos3.astype(np.uint32)

    K_p2c_max = 8
    def _map_p2c(ids_arr, ctx_tiers):
        L = len(ids_arr)
        cids = np.zeros((L, K_p2c_max), dtype=np.uint32)
        ccnt = np.zeros(L, dtype=np.uint8)
        for keys, valid, _, _ in ctx_tiers:
            pos = np.searchsorted(p2c_keys, keys)
            pos_c = np.minimum(pos, max(0, n_C_p2c - 1))
            hit = valid & (p2c_keys[pos_c] == keys)
            idx = np.where(hit)[0]
            ok = ccnt[idx] < K_p2c_max
            idx = idx[ok]
            cids[idx, ccnt[idx]] = pos_c[idx].astype(np.uint32)
            ccnt[idx] += 1
        lib.map_bitpairs_to_cids_c(
            L, K_p2c_max, _ptr(ids_arr, ctypes.c_uint16), _ptr(mh_bits, ctypes.c_uint8),
            2, _ptr(pair2_cid, ctypes.c_uint32), _ptr(cids, ctypes.c_uint32), _ptr(ccnt, ctypes.c_uint8),
        )
        lib.map_bitpairs_to_cids_c(
            L, K_p2c_max, _ptr(ids_arr, ctypes.c_uint16), _ptr(mh_bits, ctypes.c_uint8),
            3, _ptr(pair3_cid, ctypes.c_uint32), _ptr(cids, ctypes.c_uint32), _ptr(ccnt, ctypes.c_uint8),
        )
        return cids, ccnt

    tr_p2c_cids, tr_p2c_ccnt = _map_p2c(tr_ids, tr_s1_ctx)
    va_p2c_cids, va_p2c_ccnt = _map_p2c(va_ids, va_s1_ctx)

    # --- C. Stage-2 Error-Driven Split Tiers (bits 0..7 ZERO for base_key | c!) ---
    def _s2_split_tiers(ids_arr, doc_top):
        L = len(ids_arr)
        u = ids_arr.astype(np.uint64)
        bs0 = (mh_bits[ids_arr, 4] - 128).astype(np.uint64)
        dt0 = doc_top[:, 0].astype(np.uint64)
        dt1 = doc_top[:, 1].astype(np.uint64)

        def sh(arr, k):
            out = np.zeros(L, dtype=np.uint64); out[k:] = arr[:-k]; return out

        t1, t2, t3, t4 = sh(u, 1), sh(u, 2), sh(u, 3), sh(u, 4)
        s1, s2 = sh(bs0, 1), sh(bs0, 2)

        v1 = np.ones(L, dtype=bool); v1[:1] = False
        v2 = np.ones(L, dtype=bool); v2[:2] = False
        v4 = np.ones(L, dtype=bool); v4[:4] = False
        vd0 = v1 & (dt0 < 128)
        vd1 = v1 & (dt1 < 128)
        vd2 = v2 & (dt0 < 128)
        return [
            ((np.uint64(31) << 56) | (dt0 << 21) | (t1 << 8),                    vd0, 6, 28000 * m),
            ((np.uint64(32) << 56) | (dt1 << 21) | (t1 << 8),                    vd1, 8, 14000 * m),
            ((np.uint64(33) << 56) | (s2  << 21) | (t1 << 8),                    v2,  6, 24000 * m),
            ((np.uint64(34) << 56) | (dt0 << 34) | (t2 << 21) | (t1 << 8),       vd2, 4, 18000 * m),
            ((np.uint64(35) << 56) | (s2  << 15) | (s1 << 8),                    v2,  8, 18000 * m),
            ((np.uint64(36) << 56) | ((t4 & 0x7FF) << 47) | (t3 << 34) | (t2 << 21) | (t1 << 8), v4, 4, 16000 * m),
        ]

    tr_s2_sp = _s2_split_tiers(tr_ids, tr_doc_top)
    va_s2_sp = _s2_split_tiers(va_ids, va_doc_top)

    tr_yc = tok_to_cls[tr_ids]
    va_yc = tok_to_cls[va_ids]
    tr_multi = cls_sizes[tr_yc] > 1
    va_multi = cls_sizes[va_yc] > 1
    tr_yc64 = tr_yc.astype(np.uint64)
    va_yc64 = va_yc.astype(np.uint64)

    kept2_k, kept2_h = [], []
    for bkeys, valid, min_h, max_k in tr_s2_sp:
        fk = bkeys | tr_yc64
        uk, uh = _select_by_surprise_mass(fk, valid & tr_multi, surp2, s2_th, min_h, max_k)
        kept2_k.append(uk)
        kept2_h.append(uh)

    all2_k = np.concatenate(kept2_k)
    all2_h = np.concatenate(kept2_h)
    ord2 = np.argsort(all2_k)
    p2w_keys = all2_k[ord2]
    p2w_hits = all2_h[ord2]
    n_C_p2w = len(p2w_keys)

    p2w_cls = (p2w_keys & np.uint64(0xFF)).astype(np.uint8)
    p2w_widths = cls_sizes[p2w_cls].astype(np.uint64)
    p2w_row_off = np.zeros(n_C_p2w + 1, dtype=np.uint64)
    np.cumsum(p2w_widths, out=p2w_row_off[1:])

    K_p2w_max = len(tr_s2_sp)
    def _map_p2w_true(tiers, yc64, multi_m):
        L = len(yc64)
        cids = np.zeros((L, K_p2w_max), dtype=np.uint32)
        ccnt = np.zeros(L, dtype=np.uint8)
        if n_C_p2w == 0:
            return cids, ccnt
        for bkeys, valid, _, _ in tiers:
            fk = bkeys | yc64
            pos = np.searchsorted(p2w_keys, fk)
            pos_c = np.minimum(pos, n_C_p2w - 1)
            hit = valid & multi_m & (p2w_keys[pos_c] == fk)
            idx = np.where(hit)[0]
            cids[idx, ccnt[idx]] = pos_c[idx].astype(np.uint32)
            ccnt[idx] += 1
        return cids, ccnt

    tr_p2w_cids, tr_p2w_ccnt = _map_p2w_true(tr_s2_sp, tr_yc64, tr_multi)
    va_p2w_cids, va_p2w_ccnt = _map_p2w_true(va_s2_sp, va_yc64, va_multi)

    va_p2w_bkeys = np.zeros((N_va, K_p2w_max), dtype=np.uint64)
    va_p2w_bcnt = np.zeros(N_va, dtype=np.uint8)
    for bkeys, valid, _, _ in va_s2_sp:
        idx = np.where(valid)[0]
        va_p2w_bkeys[idx, va_p2w_bcnt[idx]] = bkeys[idx]
        va_p2w_bcnt[idx] += 1

    if verbose:
        avg_p2c = float(tr_p2c_ccnt[1:].mean())
        avg_p2w = float(tr_p2w_ccnt[tr_multi].mean()) if tr_multi.any() else 0.0
        print(
            f"  Pass-2 Error-Driven Splits recruited in {time.time() - t0:.1f}s | "
            f"Stage1={n_C_p2c:,} splits ({len(p2_idx2):,} b2&b1 + {len(p2_idx3):,} b3&b1 + "
            f"{n_C_p2c - len(p2_idx2) - len(p2_idx3):,} ctx/4g; avg {avg_p2c:.1f}/tok) | "
            f"Stage2={n_C_p2w:,} splits (avg {avg_p2w:.1f}/multi-tok)"
        )

    return {
        "p2c_keys": p2c_keys, "p2c_hits": p2c_hits, "n_C_p2c": n_C_p2c,
        "tr_p2c_cids": tr_p2c_cids, "tr_p2c_ccnt": tr_p2c_ccnt,
        "va_p2c_cids": va_p2c_cids, "va_p2c_ccnt": va_p2c_ccnt,
        "p2w_keys": p2w_keys, "p2w_hits": p2w_hits, "p2w_row_off": p2w_row_off, "n_C_p2w": n_C_p2w,
        "tr_p2w_cids": tr_p2w_cids, "tr_p2w_ccnt": tr_p2w_ccnt,
        "va_p2w_cids": va_p2w_cids, "va_p2w_ccnt": va_p2w_ccnt,
        "va_p2w_bkeys": va_p2w_bkeys, "va_p2w_bcnt": va_p2w_bcnt,
    }


# ======================================================================================
# 3. UNIFIED GLOBAL MAGNITUDE-FIRST INT8 PRUNING (ALL PASS-1 + MULTI-HOT + PASS-2 BANKS!)
# ======================================================================================

def _q8(x: np.ndarray) -> np.ndarray:
    return np.clip(np.where(x >= 0, (x + 2) // 4, (x - 2) // 4), -127, 127).astype(np.int8)


def prepare_v19_prune_pool(
    W_cls, W_mh1, W_cls_st, cls_hits,
    W_wrd, wrd_row_off, wrd_hits, W_mh2, W_wrd_st,
    W_p2_cls, p2c_hits, W_p2_wrd, p2w_row_off, p2w_hits,
    tok_to_cls, tok_to_loc, cls_members,
    max_budget_kb: float, overhead_kb: float,
):
    """
    Pool all sparse weight banks (Pass-1 lexical/concept + Multi-Hot bit-banks + Multi-Hot Doc State +
    Pass-2 Error-Driven Splits) into a single global magnitude-first int8 candidate pool!
    Strictly bills 2 B/weight (uint8 col + int8 val) + 4 B/active row + all static overhead!
    Table IDs:
      0 = W_cls (n_C_cls x 256)
      1 = W_mh1 (640 x 256)
      2 = W_p2_cls (n_C_p2c x 256)
      3 = W_wrd (n_C_wrd ragged)
      4 = W_mh2 (640 * 256 ragged by (mh_row, c))
      5 = W_wrd_st (133 * 256 ragged by (sb, c))
      6 = W_p2_wrd (n_C_p2w ragged)
    """
    n_C_cls, C_cls = W_cls.shape
    n_S = W_cls_st.shape[0]
    n_C_wrd = len(wrd_row_off) - 1
    n_C_p2c = W_p2_cls.shape[0] if W_p2_cls is not None else 0
    n_C_p2w = (len(p2w_row_off) - 1) if p2w_row_off is not None else 0

    Wc_q8 = _q8(W_cls)
    Wmh1_q8 = _q8(W_mh1)
    Wcs_q8 = _q8(W_cls_st)
    Ww_q8 = _q8(W_wrd)
    Wmh2_q8 = _q8(W_mh2)
    Wws_q8 = _q8(W_wrd_st)

    # Keep Stage-1 multi-hot document state (133x256, tiny!) compact & strictly billed
    cs_nz = np.abs(Wcs_q8) >= 2
    cs_r, cs_c = np.where(cs_nz)
    cs_rp = np.zeros(n_S + 1, dtype=np.uint32)
    np.cumsum(cs_nz.sum(axis=1), out=cs_rp[1:])
    cs_ci = cs_c.astype(np.uint8)
    cs_val = Wcs_q8[cs_r, cs_c].astype(np.int16) * 4
    cs_active = int((cs_nz.sum(axis=1) > 0).sum())
    cs_kb = (len(cs_ci) * 2 + cs_active * 4) / 1024.0

    rks, tbls, rows, cols, vals = [], [], [], [], []

    def _add(tid, r_arr, c_arr, v_arr, h_arr, eff_mult: int):
        if len(r_arr) == 0:
            return
        eff_mag = np.abs(v_arr).astype(np.uint64) * np.uint64(eff_mult)
        rk = (eff_mag << np.uint64(24)) | np.minimum(h_arr, 0xFFFFFF).astype(np.uint64)
        rks.append(rk)
        tbls.append(np.full(len(r_arr), tid, dtype=np.uint8))
        rows.append(r_arr.astype(np.int32))
        cols.append(c_arr.astype(np.uint8))
        vals.append(v_arr.astype(np.int8))

    # 0: W_cls (base scale 8)
    r0, c0 = np.where(np.abs(Wc_q8) >= 1)
    _add(0, r0, c0, Wc_q8[r0, c0], cls_hits[r0], 8)

    # 1: W_mh1 (640 dense high-coverage rows -> 0 header waste -> mult 7)
    r1, c1 = np.where(np.abs(Wmh1_q8) >= 2)
    _add(1, r1, c1, Wmh1_q8[r1, c1], np.full(len(r1), 50000, dtype=np.int64), 7)

    # 2: W_p2_cls (error-driven residual splits -> mult 6)
    if W_p2_cls is not None and n_C_p2c > 0:
        Wp2c_q8 = _q8(W_p2_cls)
        r2, c2 = np.where(np.abs(Wp2c_q8) >= 2)
        _add(2, r2, c2, Wp2c_q8[r2, c2], p2c_hits[r2], 6)

    # 3: W_wrd (base scale 8)
    wp = np.where(np.abs(Ww_q8) >= 1)[0]
    wr = (np.searchsorted(wrd_row_off, wp, side="right") - 1).astype(np.int32)
    wc = (wp - wrd_row_off[wr]).astype(np.uint8)
    _add(3, wr, wc, Ww_q8[wp], wrd_hits[wr], 8)

    # 4: W_mh2 (distributed Stage-2 word disambiguation -> mult 5)
    m2_b, m2_v = np.where(np.abs(Wmh2_q8) >= 2)
    m2_tok = cls_members[m2_v]
    m2_r = m2_b.astype(np.int32) * C_cls + tok_to_cls[m2_tok].astype(np.int32)
    m2_c = tok_to_loc[m2_tok].astype(np.uint8)
    _add(4, m2_r, m2_c, Wmh2_q8[m2_b, m2_v], np.full(len(m2_b), 2000, dtype=np.int64), 5)

    # 5: W_wrd_st (128-bit multi-hot doc state -> mult 6)
    ws_b, ws_v = np.where(np.abs(Wws_q8) >= 2)
    ws_tok = cls_members[ws_v]
    ws_r = ws_b.astype(np.int32) * C_cls + tok_to_cls[ws_tok].astype(np.int32)
    ws_c = tok_to_loc[ws_tok].astype(np.uint8)
    _add(5, ws_r, ws_c, Wws_q8[ws_b, ws_v], np.full(len(ws_b), 1000, dtype=np.int64), 6)

    # 6: W_p2_wrd (Stage-2 error-driven splits -> mult 6)
    if W_p2_wrd is not None and n_C_p2w > 0:
        Wp2w_q8 = _q8(W_p2_wrd)
        p2p = np.where(np.abs(Wp2w_q8) >= 2)[0]
        p2r = (np.searchsorted(p2w_row_off, p2p, side="right") - 1).astype(np.int32)
        p2c = (p2p - p2w_row_off[p2r]).astype(np.uint8)
        _add(6, p2r, p2c, Wp2w_q8[p2p], p2w_hits[p2r], 6)

    all_rk = np.concatenate(rks)
    all_tbl = np.concatenate(tbls)
    all_row = np.concatenate(rows)
    all_col = np.concatenate(cols)
    all_val = np.concatenate(vals)

    max_rem_b = int(max_budget_kb * 1024.0 - (overhead_kb + cs_kb) * 1024.0)
    max_cand = min(len(all_rk), max(30000, max_rem_b // 2 + 250000))
    if len(all_rk) <= max_cand:
        ord_p = np.argsort(-all_rk)
    else:
        part = np.argpartition(-all_rk, max_cand - 1)[:max_cand]
        ord_p = part[np.argsort(-all_rk[part])]

    return {
        "n_C_cls": n_C_cls, "C_cls": C_cls, "n_S": n_S, "n_C_wrd": n_C_wrd,
        "n_C_p2c": n_C_p2c, "n_C_p2w": n_C_p2w,
        "cs_rp": cs_rp, "cs_ci": cs_ci, "cs_val": cs_val, "cs_kb": cs_kb,
        "tbl": all_tbl[ord_p], "row": all_row[ord_p], "col": all_col[ord_p], "val": all_val[ord_p],
    }


def prune_v19_from_pool(pool: dict, budget_kb: float, overhead_kb: float):
    C_cls = pool["C_cls"]
    row_dims = [
        pool["n_C_cls"],
        640,
        max(1, pool["n_C_p2c"]),
        pool["n_C_wrd"],
        640 * C_cls,
        pool["n_S"] * C_cls,
        max(1, pool["n_C_p2w"]),
    ]
    seen = [np.zeros(d, dtype=np.uint8) for d in row_dims]
    tbl_ord, row_ord, col_ord, val_ord = pool["tbl"], pool["row"], pool["col"], pool["val"]

    rem_bytes = int(budget_kb * 1024.0 - (overhead_kb + pool["cs_kb"]) * 1024.0)
    used_b = 0
    cut = 0
    for i in range(len(tbl_ord)):
        t = int(tbl_ord[i])
        r = int(row_ord[i])
        is_new = seen[t][r] == 0
        add_b = 6 if is_new else 2
        if used_b + add_b > rem_bytes:
            break
        used_b += add_b
        if is_new:
            seen[t][r] = 1
        cut = i + 1

    t_k, r_k, c_k, v_k = tbl_ord[:cut], row_ord[:cut], col_ord[:cut], val_ord[:cut]

    def _build_csr(tid: int, n_rows: int):
        m = t_k == tid
        if not m.any():
            return np.zeros(n_rows + 1, dtype=np.uint32), np.zeros(0, dtype=np.uint8), np.zeros(0, dtype=np.int16)
        rr, cc, vv = r_k[m], c_k[m], v_k[m]
        order = np.lexsort((cc, rr))
        rr, cc, vv = rr[order], cc[order], vv[order]
        cnts = np.bincount(rr, minlength=n_rows)
        rp = np.zeros(n_rows + 1, dtype=np.uint32)
        np.cumsum(cnts, out=rp[1:])
        return rp, cc.astype(np.uint8), (vv.astype(np.int16) * 4)

    banks = [_build_csr(tid, row_dims[tid]) for tid in range(7)]
    total_kb = overhead_kb + pool["cs_kb"] + used_b / 1024.0
    nnz_by_tbl = [len(banks[tid][1]) for tid in range(7)]
    return banks, pool["cs_rp"], pool["cs_ci"], pool["cs_val"].copy(), total_kb, nnz_by_tbl


# ======================================================================================
# 4. EVALUATION HELPER (DENSE OR SPARSE, PASS 1 OR PASS 1+2!)
# ======================================================================================

def evaluate_v19(
    lib, val_ids, val_bytes, mh_bits, tok_to_cls, tok_to_loc, cls_off, cls_members, cls_sizes,
    va_cids, va_ccnt, va_wids, va_wcnt, va_bkeys, va_bcnt, ht_keys, ht_vals, ht_mask,
    va_st_bits, va_st_cnt, va_etok, va_ech, va_ecnt,
    bias_cls, w_echo_cls, bias_wrd, w_echo_wrd,
    is_sparse: int, has_p2: int,
    p2_va=None, ht2=None,
    dense=None, sparse=None,
):
    N_va = len(val_ids)
    V = len(tok_to_cls)
    C_cls = 256
    K_cls_max = va_cids.shape[1]
    K_wrd_max = va_wids.shape[1]
    E_max = va_etok.shape[1]

    y_cls_va = tok_to_cls[val_ids]
    out_wrd_off = np.zeros(N_va + 1, dtype=np.uint32)
    np.cumsum(cls_sizes[y_cls_va], out=out_wrd_off[1:])
    out_cls_scores = np.zeros((N_va, C_cls), dtype=np.int32)
    out_wrd_scores = np.zeros(int(out_wrd_off[-1]), dtype=np.int32)
    top1_cnt = ctypes.c_int32(0)
    top3_cnt = ctypes.c_int32(0)
    decode_ns = ctypes.c_uint64(0)

    K_p2c_max = p2_va["va_p2c_cids"].shape[1] if (has_p2 and p2_va is not None) else 0
    K_p2w_max = p2_va["va_p2w_cids"].shape[1] if (has_p2 and p2_va is not None) else 0

    def _g(d, k): return None if d is None else d.get(k, None)

    lib.eval_v19_int8(
        N_va, V, C_cls, K_cls_max, K_wrd_max, K_p2c_max, K_p2w_max, E_max,
        is_sparse, has_p2,
        _ptr(val_ids, ctypes.c_uint16), _ptr(mh_bits, ctypes.c_uint8),
        _ptr(tok_to_cls, ctypes.c_uint8), _ptr(tok_to_loc, ctypes.c_uint8),
        _ptr(cls_off, ctypes.c_uint16), _ptr(cls_members, ctypes.c_uint16),
        _ptr(va_cids, ctypes.c_uint32), _ptr(va_ccnt, ctypes.c_uint8),
        _ptr(va_wids, ctypes.c_uint32), _ptr(va_wcnt, ctypes.c_uint8),
        _ptr(va_bkeys, ctypes.c_uint64), _ptr(va_bcnt, ctypes.c_uint8),
        _ptr(ht_keys, ctypes.c_uint64), _ptr(ht_vals, ctypes.c_uint32), ctypes.c_uint64(int(ht_mask)),
        _ptr(_g(p2_va, "va_p2c_cids"), ctypes.c_uint32), _ptr(_g(p2_va, "va_p2c_ccnt"), ctypes.c_uint8),
        _ptr(_g(p2_va, "va_p2w_cids"), ctypes.c_uint32), _ptr(_g(p2_va, "va_p2w_ccnt"), ctypes.c_uint8),
        _ptr(_g(p2_va, "va_p2w_bkeys"), ctypes.c_uint64), _ptr(_g(p2_va, "va_p2w_bcnt"), ctypes.c_uint8),
        _ptr(ht2[0] if ht2 else None, ctypes.c_uint64), _ptr(ht2[1] if ht2 else None, ctypes.c_uint32),
        ctypes.c_uint64(int(ht2[2]) if ht2 else 0),
        _ptr(va_st_bits, ctypes.c_uint8), _ptr(va_st_cnt, ctypes.c_uint8),
        _ptr(va_etok, ctypes.c_uint16), _ptr(va_ech, ctypes.c_uint8), _ptr(va_ecnt, ctypes.c_uint8),
        _ptr(EXP_LUT_NP, ctypes.c_int32), EXP_LUT_LEN,
        _ptr(_g(dense, "W_cls_i8"), ctypes.c_int8), _ptr(_g(dense, "W_mh1_i8"), ctypes.c_int8),
        _ptr(_g(dense, "W_cls_st_i8"), ctypes.c_int8), _ptr(_g(dense, "W_p2_cls_i8"), ctypes.c_int8),
        _ptr(_g(dense, "W_wrd_i8"), ctypes.c_int8), _ptr(_g(dense, "wrd_row_off"), ctypes.c_uint64),
        _ptr(_g(dense, "W_mh2_i8"), ctypes.c_int8), _ptr(_g(dense, "W_wrd_st_i8"), ctypes.c_int8),
        _ptr(_g(dense, "W_p2_wrd_i8"), ctypes.c_int8), _ptr(_g(dense, "p2w_row_off"), ctypes.c_uint64),
        _ptr(_g(sparse, "c_rp"), ctypes.c_uint32), _ptr(_g(sparse, "c_ci"), ctypes.c_uint8), _ptr(_g(sparse, "c_vi8"), ctypes.c_int8),
        _ptr(_g(sparse, "mh1_rp"), ctypes.c_uint32), _ptr(_g(sparse, "mh1_ci"), ctypes.c_uint8), _ptr(_g(sparse, "mh1_vi8"), ctypes.c_int8),
        _ptr(_g(sparse, "cs_rp"), ctypes.c_uint32), _ptr(_g(sparse, "cs_ci"), ctypes.c_uint8), _ptr(_g(sparse, "cs_vi8"), ctypes.c_int8),
        _ptr(_g(sparse, "p2c_rp"), ctypes.c_uint32), _ptr(_g(sparse, "p2c_ci"), ctypes.c_uint8), _ptr(_g(sparse, "p2c_vi8"), ctypes.c_int8),
        _ptr(_g(sparse, "w_rp"), ctypes.c_uint32), _ptr(_g(sparse, "w_ci"), ctypes.c_uint8), _ptr(_g(sparse, "w_vi8"), ctypes.c_int8),
        _ptr(_g(sparse, "mh2_rp"), ctypes.c_uint32), _ptr(_g(sparse, "mh2_ci"), ctypes.c_uint8), _ptr(_g(sparse, "mh2_vi8"), ctypes.c_int8),
        _ptr(_g(sparse, "ws_rp"), ctypes.c_uint32), _ptr(_g(sparse, "ws_ci"), ctypes.c_uint8), _ptr(_g(sparse, "ws_vi8"), ctypes.c_int8),
        _ptr(_g(sparse, "p2w_rp"), ctypes.c_uint32), _ptr(_g(sparse, "p2w_ci"), ctypes.c_uint8), _ptr(_g(sparse, "p2w_vi8"), ctypes.c_int8),
        _ptr(bias_cls, ctypes.c_int32), _ptr(w_echo_cls, ctypes.c_int32),
        _ptr(bias_wrd, ctypes.c_int32), _ptr(w_echo_wrd, ctypes.c_int32),
        _ptr(out_cls_scores, ctypes.c_int32), _ptr(out_wrd_scores, ctypes.c_int32), _ptr(out_wrd_off, ctypes.c_uint32),
        ctypes.byref(top1_cnt), ctypes.byref(top3_cnt), ctypes.byref(decode_ns),
    )

    bpb_96, bpb_cal, bpb_c, bpb_w, tau_c, tau_w, cls_top1 = compute_exact_chain_rule_bpb(
        out_cls_scores, out_wrd_scores, out_wrd_off, val_ids, tok_to_cls, tok_to_loc, cls_sizes, val_bytes
    )
    top1 = top1_cnt.value / float(N_va - 1) * 100.0
    top3 = top3_cnt.value / float(N_va - 1) * 100.0
    us_tok = (decode_ns.value / 1000.0) / float(N_va - 1)
    return {
        "bpb_96": bpb_96, "bpb_cal": bpb_cal, "bpb_c": bpb_c, "bpb_w": bpb_w,
        "tau_c": tau_c, "tau_w": tau_w, "cls_top1": cls_top1,
        "top1": top1, "top3": top3, "us_tok": us_tok,
    }


# ======================================================================================
# 5. MAIN RUNNER (WT2 10.9 MB & WT103 50.0 MB, CHECKPOINTED STAGE-BY-STAGE!)
# ======================================================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", choices=["wt2", "wt103_50m"], default="wt2")
    parser.add_argument("--stage", choices=["all", "pass1", "pass1_a", "pass1_b", "pass2", "pass2_a", "pass2_b", "budgets"], default="all")
    parser.add_argument("--epochs", type=int, default=4, help="Pass-1 epochs")
    parser.add_argument("--p2-epochs", type=int, default=3, help="Pass-2 frozen-residual epochs")
    parser.add_argument("--budgets", type=str, default="4,8", help="Comma-separated MB budgets")
    args = parser.parse_args()

    lib = load_v19_kernel()
    t_start = time.time()

    b2 = get_wikitext2_bpe8192()
    vocab = b2["vocab"]
    va_ids = np.ascontiguousarray(b2["val_100k_ids"], dtype=np.uint16)
    val_bytes = int(b2["val_100k_bytes"])
    V = len(vocab)

    if args.scale == "wt2":
        tr_ids = np.ascontiguousarray(b2["train_full_ids"], dtype=np.uint16)
        train_bytes = int(b2["train_full_bytes"])
        scale_mult = 1
        ckpt_prep = "/tmp/v19_wt2_prep.npz"
        ckpt_p1 = "/tmp/v19_wt2_pass1.npz"
        ckpt_p2 = "/tmp/v19_wt2_pass2.npz"
        label = "WikiText-2 (10.9 MB, BPE-8192)"
    else:
        b103 = get_wikitext103_50m_bpe8192()
        tr_ids = np.ascontiguousarray(b103["train_50m_ids"], dtype=np.uint16)
        train_bytes = int(b103["train_50m_bytes"])
        scale_mult = 2
        ckpt_prep = "/tmp/v19_wt103_prep.npz"
        ckpt_p1 = "/tmp/v19_wt103_pass1.npz"
        ckpt_p2 = "/tmp/v19_wt103_pass2.npz"
        label = "WikiText-103 (50.0 MB, BPE-8192)"

    N_tr, N_va = len(tr_ids), len(va_ids)
    E_max = 16

    print("=" * 112)
    print(f"v19 MULTI-HOT DISTRIBUTED BIT-CODES + ERROR-DRIVEN CONCEPT SPLITTING — {label}")
    print(f"Train: {N_tr:,} toks ({train_bytes:,} B) | Val-100KB: {N_va:,} toks ({val_bytes:,} B) | Stage: {args.stage}")
    print("=" * 112)

    if os.path.exists(ckpt_prep) and args.stage not in ("all", "pass1", "pass1_a"):
        t_ld = time.time()
        pr = np.load(ckpt_prep)
        tok_to_cls, tok_to_loc = pr["tok_to_cls"], pr["tok_to_loc"]
        cls_off, cls_members, cls_sizes = pr["cls_off"], pr["cls_members"], pr["cls_sizes"]
        mh_bits = pr["mh_bits"]
        tr_st_bits, tr_st_cnt, tr_doc_top = pr["tr_st_bits"], pr["tr_st_cnt"], pr["tr_doc_top"]
        va_st_bits, va_st_cnt, va_doc_top = pr["va_st_bits"], pr["va_st_cnt"], pr["va_doc_top"]
        tr_etok, tr_ech, tr_ecnt = pr["tr_etok"], pr["tr_ech"], pr["tr_ecnt"]
        va_etok, va_ech, va_ecnt = pr["va_etok"], pr["va_ech"], pr["va_ecnt"]
        cls_hits, tr_cids, tr_ccnt = pr["cls_hits"], pr["tr_cids"], pr["tr_ccnt"]
        va_cids, va_ccnt = pr["va_cids"], pr["va_ccnt"]
        wrd_keys, wrd_hits, wrd_row_off = pr["wrd_keys"], pr["wrd_hits"], pr["wrd_row_off"]
        tr_wids, tr_wcnt = pr["tr_wids"], pr["tr_wcnt"]
        va_wids, va_wcnt, va_bkeys, va_bcnt = pr["va_wids"], pr["va_wcnt"], pr["va_bkeys"], pr["va_bcnt"]
        n_C_cls = len(cls_hits)
        n_C_wrd = len(wrd_hits)
        ht_keys, ht_vals, ht_mask = build_ht(lib, wrd_keys)
        total_wrd_cells = int(wrd_row_off[-1])
        print(f"  Loaded cached Pass-1 prep <- {ckpt_prep} in {time.time() - t_ld:.1f}s | Stage1={n_C_cls:,} | Stage2={n_C_wrd:,}")
    else:
        # 1. Exact v15 concept tree (apples-to-apples Stage 1/2 partition) + v19 K=8/256 Multi-Hot Codes
        (
            tok_to_cls, tok_to_loc, cls_off, cls_members, cls_sizes,
            pos_tok, topic_tok, parity_toks, rare_tok, nl_id,
        ) = build_v15_concept_hierarchy(tr_ids, V, vocab, n_singletons=24, max_cls_size=52, verbose=(args.stage in ("all", "pass1", "pass1_a")))
        mh_bits, is_glue, proto_names = build_v19_multihot_codes(tr_ids, V, vocab, verbose=(args.stage in ("all", "pass1", "pass1_a")))

        # 2. Extract 128-bit Multi-Hot Rolling Document State + v15 Topic + 512-tok Article Cache (pure C99!)
        def _extract_state(ids_arr):
            L = len(ids_arr)
            st_bits = np.zeros((L, 12), dtype=np.uint8)
            st_cnt  = np.zeros(L, dtype=np.uint8)
            doc_top = np.zeros((L, 2), dtype=np.uint8)
            toptop  = np.zeros(L, dtype=np.uint8)
            etok    = np.zeros((L, E_max), dtype=np.uint16)
            ech     = np.zeros((L, E_max), dtype=np.uint8)
            ecnt    = np.zeros(L, dtype=np.uint8)
            lib.extract_v19_multihot_state_and_cache(
                L, E_max,
                _ptr(ids_arr, ctypes.c_uint16), _ptr(pos_tok, ctypes.c_uint8),
                _ptr(topic_tok, ctypes.c_uint8), _ptr(tok_to_cls, ctypes.c_uint8),
                _ptr(mh_bits, ctypes.c_uint8), _ptr(is_glue, ctypes.c_uint8),
                _ptr(parity_toks, ctypes.c_uint16), _ptr(rare_tok, ctypes.c_uint8),
                ctypes.c_uint16(int(nl_id)),
                _ptr(st_bits, ctypes.c_uint8), _ptr(st_cnt, ctypes.c_uint8),
                _ptr(doc_top, ctypes.c_uint8), _ptr(toptop, ctypes.c_uint8),
                _ptr(etok, ctypes.c_uint16), _ptr(ech, ctypes.c_uint8), _ptr(ecnt, ctypes.c_uint8),
            )
            return st_bits, st_cnt, doc_top, toptop, etok, ech, ecnt

        t_st = time.time()
        tr_st_bits, tr_st_cnt, tr_doc_top, tr_toptop, tr_etok, tr_ech, tr_ecnt = _extract_state(tr_ids)
        va_st_bits, va_st_cnt, va_doc_top, va_toptop, va_etok, va_ech, va_ecnt = _extract_state(va_ids)
        print(f"  Multi-Hot 128b Doc State + 512-tok Cache extracted in {time.time() - t_st:.1f}s")

        # 3. Build Pass-1 exact anchored Stage-1 & Stage-2 clause tables (100% strict superset of v15!)
        t_cl = time.time()
        tr_s1_tiers = compute_stage1_tier_keys(tr_ids, tok_to_cls, pos_tok, tr_toptop, scale_mult=scale_mult)
        va_s1_tiers = compute_stage1_tier_keys(va_ids, tok_to_cls, pos_tok, va_toptop, scale_mult=scale_mult)
        cls_keys, cls_hits, n_C_cls, tr_cids, tr_ccnt, va_cids, va_ccnt = build_stage1_tables(tr_s1_tiers, va_s1_tiers)

        tr_s2_tiers = compute_stage2_base_tiers(tr_ids, tok_to_cls, pos_tok, tr_toptop, scale_mult=scale_mult)
        va_s2_tiers = compute_stage2_base_tiers(va_ids, tok_to_cls, pos_tok, va_toptop, scale_mult=scale_mult)
        (
            wrd_keys, wrd_hits, wrd_cls, wrd_row_off, n_C_wrd,
            tr_wids, tr_wcnt, va_wids, va_wcnt, va_bkeys, va_bcnt,
        ) = build_stage2_tables(tr_s2_tiers, va_s2_tiers, tok_to_cls[tr_ids], tok_to_cls[va_ids], cls_sizes)
        ht_keys, ht_vals, ht_mask = build_ht(lib, wrd_keys)
        total_wrd_cells = int(wrd_row_off[-1])
        print(f"  Pass-1 Clauses built in {time.time() - t_cl:.1f}s | Stage1={n_C_cls:,} + 640 MH | Stage2={n_C_wrd:,} ({total_wrd_cells:,} cells) + 640 MH")
        if args.scale == "wt103_50m":
            t_sv = time.time()
            np.savez(
                ckpt_prep,
                tok_to_cls=tok_to_cls, tok_to_loc=tok_to_loc,
                cls_off=cls_off, cls_members=cls_members, cls_sizes=cls_sizes, mh_bits=mh_bits,
                tr_st_bits=tr_st_bits, tr_st_cnt=tr_st_cnt, tr_doc_top=tr_doc_top,
                va_st_bits=va_st_bits, va_st_cnt=va_st_cnt, va_doc_top=va_doc_top,
                tr_etok=tr_etok, tr_ech=tr_ech, tr_ecnt=tr_ecnt,
                va_etok=va_etok, va_ech=va_ech, va_ecnt=va_ecnt,
                cls_hits=cls_hits, tr_cids=tr_cids, tr_ccnt=tr_ccnt, va_cids=va_cids, va_ccnt=va_ccnt,
                wrd_keys=wrd_keys, wrd_hits=wrd_hits, wrd_row_off=wrd_row_off,
                tr_wids=tr_wids, tr_wcnt=tr_wcnt, va_wids=va_wids, va_wcnt=va_wcnt, va_bkeys=va_bkeys, va_bcnt=va_bcnt,
            )
            print(f"  Cached Pass-1 prep -> {ckpt_prep} in {time.time() - t_sv:.1f}s")

    # Exact v15 fixed metadata overhead (vocab + merges + maps + biases) + v19 64.0 KB mh_bits table!
    vocab_bytes = sum(len(s.encode("utf-8")) + 1 for s in vocab) + len(b2["merges"]) * 4
    meta_bytes = vocab_bytes + V * 6 + 257 * 2 + 256 * 2 + V * 2 + V * 8
    overhead_kb = meta_bytes / 1024.0
    echo_cls_cap = np.array([288, 224, 160, 128, 128], dtype=np.int32)
    echo_wrd_cap = np.array([384, 288, 192, 160, 192], dtype=np.int32)
    w_clamp = 508
    ckpt_p1_mid = ckpt_p1.replace(".npz", "_mid.npz")
    ckpt_p2_mid = ckpt_p2.replace(".npz", "_mid.npz")

    # ==================================================================================
    # STAGE 1: PASS 1 — MULTI-HOT DISTRIBUTED BIT-CODE TRAINING (EXACT v15 ANNEALING!)
    # ==================================================================================
    if args.stage in ("all", "pass1", "pass1_a", "pass1_b"):
        print(f"\n--- [PASS 1 ({args.stage})] Training Multi-Hot Distributed Bit-Code Tsetlin-LM (Zero Floats / Zero Backprop) ---")
        if args.stage == "pass1_b":
            ckm = np.load(ckpt_p1_mid)
            W_cls, W_mh1, W_cls_st = ckm["W_cls"].copy(), ckm["W_mh1"].copy(), ckm["W_cls_st"].copy()
            bias_cls, w_echo_cls = ckm["bias_cls"].copy(), ckm["w_echo_cls"].copy()
            W_wrd, W_mh2, W_wrd_st = ckm["W_wrd"].copy(), ckm["W_mh2"].copy(), ckm["W_wrd_st"].copy()
            bias_wrd, w_echo_wrd = ckm["bias_wrd"].copy(), ckm["w_echo_wrd"].copy()
            ep_lo, ep_hi = min(2, args.epochs), args.epochs
            print(f"  Resumed Pass-1 mid checkpoint <- {ckpt_p1_mid} (running epochs {ep_lo + 1}..{ep_hi})")
        else:
            W_cls = np.zeros((n_C_cls, 256), dtype=np.int16)
            W_mh1 = np.zeros((640, 256), dtype=np.int16)
            W_cls_st = np.zeros((133, 256), dtype=np.int16)
            bias_cls = np.zeros(256, dtype=np.int32)
            w_echo_cls = np.array([64, 48, 32, 24, 24], dtype=np.int32)

            W_wrd = np.zeros(total_wrd_cells, dtype=np.int16)
            W_mh2 = np.zeros((640, V), dtype=np.int16)
            W_wrd_st = np.zeros((133, V), dtype=np.int16)
            bias_wrd = np.zeros(V, dtype=np.int32)
            w_echo_wrd = np.array([96, 64, 48, 32, 32], dtype=np.int32)
            ep_lo = 0
            ep_hi = min(2, args.epochs) if args.stage == "pass1_a" else args.epochs

        # Exact v15 annealing schedule (10,5,2,1 / 12,6,3,1, l1=2,1,0,0) + variance-normalized MH/ST
        sched_c  = [10, 5, 2, 1, 1]
        sched_w  = [12, 6, 3, 1, 1]
        sched_mh = [6,  3, 2, 1, 1]
        sched_st = [5,  3, 1, 1, 1]
        sched_l1 = [2,  1, 0, 0, 0]

        for ep in range(ep_lo, ep_hi):
            t_ep = time.time()
            rng_ep = np.random.default_rng(42 + ep * 1009)
            perm = rng_ep.permutation(N_tr).astype(np.uint32)
            st_c = sched_c[min(ep, len(sched_c) - 1)]
            st_w = sched_w[min(ep, len(sched_w) - 1)]
            st_h = sched_mh[min(ep, len(sched_mh) - 1)]
            st_s = sched_st[min(ep, len(sched_st) - 1)]
            ec_s = max(1, st_c // 2)
            lib.train_epoch_v19_pass1(
                N_tr, V, 256, tr_cids.shape[1], tr_wids.shape[1], E_max,
                _ptr(perm, ctypes.c_uint32), _ptr(tr_ids, ctypes.c_uint16), _ptr(mh_bits, ctypes.c_uint8),
                _ptr(tok_to_cls, ctypes.c_uint8), _ptr(tok_to_loc, ctypes.c_uint8), _ptr(cls_off, ctypes.c_uint16),
                _ptr(tr_cids, ctypes.c_uint32), _ptr(tr_ccnt, ctypes.c_uint8),
                _ptr(tr_wids, ctypes.c_uint32), _ptr(tr_wcnt, ctypes.c_uint8), _ptr(wrd_row_off, ctypes.c_uint64),
                _ptr(tr_st_bits, ctypes.c_uint8), _ptr(tr_st_cnt, ctypes.c_uint8),
                _ptr(tr_etok, ctypes.c_uint16), _ptr(tr_ech, ctypes.c_uint8), _ptr(tr_ecnt, ctypes.c_uint8),
                _ptr(EXP_LUT_NP, ctypes.c_int32), EXP_LUT_LEN,
                _ptr(W_cls, ctypes.c_int16), _ptr(W_mh1, ctypes.c_int16), _ptr(W_cls_st, ctypes.c_int16),
                _ptr(bias_cls, ctypes.c_int32), _ptr(w_echo_cls, ctypes.c_int32), _ptr(echo_cls_cap, ctypes.c_int32),
                _ptr(W_wrd, ctypes.c_int16), _ptr(W_mh2, ctypes.c_int16), _ptr(W_wrd_st, ctypes.c_int16),
                _ptr(bias_wrd, ctypes.c_int32), _ptr(w_echo_wrd, ctypes.c_int32), _ptr(echo_wrd_cap, ctypes.c_int32),
                st_c, st_w, st_h, st_s, ec_s, w_clamp, ctypes.c_uint64(1337 * (ep + 1) + 42),
            )
            l1 = sched_l1[min(ep, len(sched_l1) - 1)]
            if l1 > 0:
                lib.apply_l1_shrink_i16(_ptr(W_cls, ctypes.c_int16), ctypes.c_uint64(W_cls.size), l1)
                lib.apply_l1_shrink_i16(_ptr(W_wrd, ctypes.c_int16), ctypes.c_uint64(W_wrd.size), l1)
            dt = time.time() - t_ep
            print(f"  Pass-1 Epoch {ep + 1}/{args.epochs} (step={st_c}/{st_w}, mh={st_h}, l1={l1}) done in {dt:.1f}s ({N_tr / dt:,.0f} tok/s)")

        if args.stage == "pass1_a":
            np.savez(
                ckpt_p1_mid,
                W_cls=W_cls, W_mh1=W_mh1, W_cls_st=W_cls_st, bias_cls=bias_cls, w_echo_cls=w_echo_cls,
                W_wrd=W_wrd, W_mh2=W_mh2, W_wrd_st=W_wrd_st, bias_wrd=bias_wrd, w_echo_wrd=w_echo_wrd,
            )
            print(f"  Saved Pass-1 mid checkpoint -> {ckpt_p1_mid}")
            return

        W_cls_i8 = _q8(W_cls)
        W_mh1_i8 = _q8(W_mh1)
        W_cls_st_i8 = _q8(W_cls_st)
        W_wrd_i8 = _q8(W_wrd)
        W_mh2_i8 = _q8(W_mh2)
        W_wrd_st_i8 = _q8(W_wrd_st)

        r_p1 = evaluate_v19(
            lib, va_ids, val_bytes, mh_bits, tok_to_cls, tok_to_loc, cls_off, cls_members, cls_sizes,
            va_cids, va_ccnt, va_wids, va_wcnt, va_bkeys, va_bcnt, ht_keys, ht_vals, ht_mask,
            va_st_bits, va_st_cnt, va_etok, va_ech, va_ecnt,
            bias_cls, w_echo_cls, bias_wrd, w_echo_wrd,
            is_sparse=0, has_p2=0,
            dense={
                "W_cls_i8": W_cls_i8, "W_mh1_i8": W_mh1_i8, "W_cls_st_i8": W_cls_st_i8,
                "W_wrd_i8": W_wrd_i8, "wrd_row_off": wrd_row_off, "W_mh2_i8": W_mh2_i8, "W_wrd_st_i8": W_wrd_st_i8,
            },
        )
        nnz_p1 = sum(int((a != 0).sum()) for a in (W_cls_i8, W_mh1_i8, W_cls_st_i8, W_wrd_i8, W_mh2_i8, W_wrd_st_i8))
        mb_p1 = (overhead_kb * 1024 + nnz_p1 * 2 + (n_C_cls + n_C_wrd + 773) * 4) / (1024.0 * 1024.0)
        print(
            f"  [PASS-1 FULL int8] {mb_p1:6.2f} MB | Val-100KB BPB: {r_p1['bpb_cal']:.3f} (nat96={r_p1['bpb_96']:.3f} | "
            f"Cls={r_p1['bpb_c']:.3f} + Wrd={r_p1['bpb_w']:.3f}) | "
            f"Causal T1={r_p1['top1']:.2f}% T3={r_p1['top3']:.2f}% (ClsT1={r_p1['cls_top1']:.2f}%) | "
            f"{r_p1['us_tok']:.2f} us/tok ({1e6 / max(1e-3, r_p1['us_tok']):,.0f} tok/s)"
        )

        np.savez(
            ckpt_p1,
            W_cls=W_cls, W_mh1=W_mh1, W_cls_st=W_cls_st, bias_cls=bias_cls, w_echo_cls=w_echo_cls,
            W_wrd=W_wrd, W_mh2=W_mh2, W_wrd_st=W_wrd_st, bias_wrd=bias_wrd, w_echo_wrd=w_echo_wrd,
        )
        print(f"  Saved Pass-1 checkpoint -> {ckpt_p1}")
        if args.stage in ("pass1", "pass1_b"):
            return
    else:
        ck1 = np.load(ckpt_p1)
        W_cls, W_mh1, W_cls_st = ck1["W_cls"], ck1["W_mh1"], ck1["W_cls_st"]
        bias_cls, w_echo_cls = ck1["bias_cls"].copy(), ck1["w_echo_cls"].copy()
        W_wrd, W_mh2, W_wrd_st = ck1["W_wrd"], ck1["W_mh2"], ck1["W_wrd_st"]
        bias_wrd, w_echo_wrd = ck1["bias_wrd"].copy(), ck1["w_echo_wrd"].copy()
        W_cls_i8, W_mh1_i8, W_cls_st_i8 = _q8(W_cls), _q8(W_mh1), _q8(W_cls_st)
        W_wrd_i8, W_mh2_i8, W_wrd_st_i8 = _q8(W_wrd), _q8(W_mh2), _q8(W_wrd_st)
        print(f"  Loaded Pass-1 checkpoint <- {ckpt_p1}")

    # ==================================================================================
    # STAGE 2: PASS 2 — FROZEN PASS-1 BOLTZMANN SURPRISE AUDIT + ERROR-DRIVEN SPLITTING!
    # ==================================================================================
    if args.stage in ("all", "pass2", "pass2_a", "pass2_b"):
        print(f"\n--- [PASS 2 ({args.stage})] Frozen Pass-1 Boltzmann Surprise Audit -> Error-Driven Concept/Bit-Conjunction Splitting ---")
        p2_eps = max(args.p2_epochs, 2)
        if p2_eps == 2:
            sched_p2 = [4, 1]
            l1_p2    = [1, 0]
        else:
            sched_p2 = [5, 2, 1]
            l1_p2    = [2, 1, 0]

        if args.stage == "pass2_b":
            ck2m = np.load(ckpt_p2_mid)
            W_p2_cls, W_p2_wrd = ck2m["W_p2_cls"].copy(), ck2m["W_p2_wrd"].copy()
            p2 = {k: ck2m[k] for k in ck2m.files if k not in ("W_p2_cls", "W_p2_wrd")}
            p2["n_C_p2c"] = len(p2["p2c_keys"])
            p2["n_C_p2w"] = len(p2["p2w_keys"])
            ht2_keys, ht2_vals, ht2_mask = build_ht(lib, p2["p2w_keys"])
            ep2_lo, ep2_hi = 1, p2_eps
            print(f"  Resumed Pass-2 mid checkpoint <- {ckpt_p2_mid} (running epochs {ep2_lo + 1}..{ep2_hi})")
        else:
            t_au = time.time()
            surp1 = np.zeros(N_tr, dtype=np.uint16)
            surp2 = np.zeros(N_tr, dtype=np.uint16)
            lib.audit_v19_pass1_surprise(
                N_tr, V, 256, tr_cids.shape[1], tr_wids.shape[1], E_max,
                _ptr(tr_ids, ctypes.c_uint16), _ptr(mh_bits, ctypes.c_uint8),
                _ptr(tok_to_cls, ctypes.c_uint8), _ptr(tok_to_loc, ctypes.c_uint8), _ptr(cls_off, ctypes.c_uint16),
                _ptr(tr_cids, ctypes.c_uint32), _ptr(tr_ccnt, ctypes.c_uint8),
                _ptr(tr_wids, ctypes.c_uint32), _ptr(tr_wcnt, ctypes.c_uint8), _ptr(wrd_row_off, ctypes.c_uint64),
                _ptr(tr_st_bits, ctypes.c_uint8), _ptr(tr_st_cnt, ctypes.c_uint8),
                _ptr(tr_etok, ctypes.c_uint16), _ptr(tr_ech, ctypes.c_uint8), _ptr(tr_ecnt, ctypes.c_uint8),
                _ptr(EXP_LUT_NP, ctypes.c_int32), EXP_LUT_LEN, _ptr(LOG2_Q16_LUT, ctypes.c_uint16),
                _ptr(W_cls_i8, ctypes.c_int8), _ptr(W_mh1_i8, ctypes.c_int8), _ptr(W_cls_st_i8, ctypes.c_int8),
                _ptr(bias_cls, ctypes.c_int32), _ptr(w_echo_cls, ctypes.c_int32),
                _ptr(W_wrd_i8, ctypes.c_int8), _ptr(W_mh2_i8, ctypes.c_int8), _ptr(W_wrd_st_i8, ctypes.c_int8),
                _ptr(bias_wrd, ctypes.c_int32), _ptr(w_echo_wrd, ctypes.c_int32),
                _ptr(surp1, ctypes.c_uint16), _ptr(surp2, ctypes.c_uint16),
            )
            hi1_pct = float((surp1[1:] >= 220).mean()) * 100.0
            hi2_pct = float((surp2[1:] >= 160).mean()) * 100.0
            print(
                f"  Surprise Audit finished in {time.time() - t_au:.1f}s | "
                f"Mean Train Surprise: S1={surp1[1:].mean() / 100.0:.2f}b (hi>=2.2b: {hi1_pct:.1f}%), "
                f"S2={surp2[1:].mean() / 100.0:.2f}b (hi>=1.6b: {hi2_pct:.1f}%)"
            )
            prev_surp = np.bincount(tr_ids[:-1].astype(np.int64), weights=(surp1[1:].astype(np.int64) + surp2[1:].astype(np.int64)), minlength=V)
            top_amb = np.argsort(-prev_surp)[:8]
            print("  Top Pass-1 Highest-Surprise Preceding Contexts:", [repr(vocab[int(w)].strip()) for w in top_amb])

            p2 = build_v19_pass2_error_splits(
                lib, tr_ids, va_ids, mh_bits, tok_to_cls, cls_sizes, tr_doc_top, va_doc_top,
                surp1, surp2, scale_mult=scale_mult, verbose=True,
            )
            ht2_keys, ht2_vals, ht2_mask = build_ht(lib, p2["p2w_keys"])
            W_p2_cls = np.zeros((p2["n_C_p2c"], 256), dtype=np.int16)
            W_p2_wrd = np.zeros(int(p2["p2w_row_off"][-1]), dtype=np.int16)
            ep2_lo = 0
            ep2_hi = 1 if args.stage == "pass2_a" else p2_eps

        for ep in range(ep2_lo, ep2_hi):
            t_ep = time.time()
            rng_p2 = np.random.default_rng(137 + ep * 2017)
            perm = rng_p2.permutation(N_tr).astype(np.uint32)
            sp2 = sched_p2[min(ep, len(sched_p2) - 1)]
            lib.train_epoch_v19_pass2_residual(
                N_tr, V, 256, tr_cids.shape[1], tr_wids.shape[1],
                p2["tr_p2c_cids"].shape[1], p2["tr_p2w_cids"].shape[1], E_max,
                _ptr(perm, ctypes.c_uint32), _ptr(tr_ids, ctypes.c_uint16), _ptr(mh_bits, ctypes.c_uint8),
                _ptr(tok_to_cls, ctypes.c_uint8), _ptr(tok_to_loc, ctypes.c_uint8), _ptr(cls_off, ctypes.c_uint16),
                _ptr(tr_cids, ctypes.c_uint32), _ptr(tr_ccnt, ctypes.c_uint8),
                _ptr(tr_wids, ctypes.c_uint32), _ptr(tr_wcnt, ctypes.c_uint8), _ptr(wrd_row_off, ctypes.c_uint64),
                _ptr(p2["tr_p2c_cids"], ctypes.c_uint32), _ptr(p2["tr_p2c_ccnt"], ctypes.c_uint8),
                _ptr(p2["tr_p2w_cids"], ctypes.c_uint32), _ptr(p2["tr_p2w_ccnt"], ctypes.c_uint8),
                _ptr(p2["p2w_row_off"], ctypes.c_uint64),
                _ptr(tr_st_bits, ctypes.c_uint8), _ptr(tr_st_cnt, ctypes.c_uint8),
                _ptr(tr_etok, ctypes.c_uint16), _ptr(tr_ech, ctypes.c_uint8), _ptr(tr_ecnt, ctypes.c_uint8),
                _ptr(EXP_LUT_NP, ctypes.c_int32), EXP_LUT_LEN,
                _ptr(W_cls_i8, ctypes.c_int8), _ptr(W_mh1_i8, ctypes.c_int8), _ptr(W_cls_st_i8, ctypes.c_int8),
                _ptr(bias_cls, ctypes.c_int32), _ptr(w_echo_cls, ctypes.c_int32),
                _ptr(W_wrd_i8, ctypes.c_int8), _ptr(W_mh2_i8, ctypes.c_int8), _ptr(W_wrd_st_i8, ctypes.c_int8),
                _ptr(bias_wrd, ctypes.c_int32), _ptr(w_echo_wrd, ctypes.c_int32),
                _ptr(W_p2_cls, ctypes.c_int16), _ptr(W_p2_wrd, ctypes.c_int16),
                sp2, sp2, w_clamp, ctypes.c_uint64(7777 + ep * 4099),
            )
            l1 = l1_p2[min(ep, len(l1_p2) - 1)]
            if l1 > 0:
                lib.apply_l1_shrink_i16(_ptr(W_p2_cls, ctypes.c_int16), ctypes.c_uint64(W_p2_cls.size), l1)
                lib.apply_l1_shrink_i16(_ptr(W_p2_wrd, ctypes.c_int16), ctypes.c_uint64(W_p2_wrd.size), l1)
            dt = time.time() - t_ep
            print(f"  Pass-2 Residual Epoch {ep + 1}/{p2_eps} (step={sp2}, l1={l1}) done in {dt:.1f}s ({N_tr / dt:,.0f} tok/s)")

        if args.stage == "pass2_a":
            np.savez(
                ckpt_p2_mid,
                W_p2_cls=W_p2_cls, W_p2_wrd=W_p2_wrd,
                p2c_keys=p2["p2c_keys"], p2c_hits=p2["p2c_hits"],
                tr_p2c_cids=p2["tr_p2c_cids"], tr_p2c_ccnt=p2["tr_p2c_ccnt"],
                va_p2c_cids=p2["va_p2c_cids"], va_p2c_ccnt=p2["va_p2c_ccnt"],
                p2w_keys=p2["p2w_keys"], p2w_hits=p2["p2w_hits"], p2w_row_off=p2["p2w_row_off"],
                tr_p2w_cids=p2["tr_p2w_cids"], tr_p2w_ccnt=p2["tr_p2w_ccnt"],
                va_p2w_cids=p2["va_p2w_cids"], va_p2w_ccnt=p2["va_p2w_ccnt"],
                va_p2w_bkeys=p2["va_p2w_bkeys"], va_p2w_bcnt=p2["va_p2w_bcnt"],
            )
            print(f"  Saved Pass-2 mid checkpoint -> {ckpt_p2_mid}")
            return

        W_p2_cls_i8 = _q8(W_p2_cls)
        W_p2_wrd_i8 = _q8(W_p2_wrd)

        r_p2 = evaluate_v19(
            lib, va_ids, val_bytes, mh_bits, tok_to_cls, tok_to_loc, cls_off, cls_members, cls_sizes,
            va_cids, va_ccnt, va_wids, va_wcnt, va_bkeys, va_bcnt, ht_keys, ht_vals, ht_mask,
            va_st_bits, va_st_cnt, va_etok, va_ech, va_ecnt,
            bias_cls, w_echo_cls, bias_wrd, w_echo_wrd,
            is_sparse=0, has_p2=1, p2_va=p2, ht2=(ht2_keys, ht2_vals, ht2_mask),
            dense={
                "W_cls_i8": W_cls_i8, "W_mh1_i8": W_mh1_i8, "W_cls_st_i8": W_cls_st_i8, "W_p2_cls_i8": W_p2_cls_i8,
                "W_wrd_i8": W_wrd_i8, "wrd_row_off": wrd_row_off, "W_mh2_i8": W_mh2_i8, "W_wrd_st_i8": W_wrd_st_i8,
                "W_p2_wrd_i8": W_p2_wrd_i8, "p2w_row_off": p2["p2w_row_off"],
            },
        )
        nnz_all = sum(int((a != 0).sum()) for a in (W_cls_i8, W_mh1_i8, W_cls_st_i8, W_p2_cls_i8, W_wrd_i8, W_mh2_i8, W_wrd_st_i8, W_p2_wrd_i8))
        mb_all = (overhead_kb * 1024 + nnz_all * 2 + (n_C_cls + n_C_wrd + p2["n_C_p2c"] + p2["n_C_p2w"] + 773) * 4) / (1024.0 * 1024.0)
        print(
            f"  [PASS-1+2 FULL int8] {mb_all:6.2f} MB | Val-100KB BPB: {r_p2['bpb_cal']:.3f} (nat96={r_p2['bpb_96']:.3f} | "
            f"Cls={r_p2['bpb_c']:.3f} + Wrd={r_p2['bpb_w']:.3f}) | "
            f"Causal T1={r_p2['top1']:.2f}% T3={r_p2['top3']:.2f}% (ClsT1={r_p2['cls_top1']:.2f}%) | "
            f"{r_p2['us_tok']:.2f} us/tok ({1e6 / max(1e-3, r_p2['us_tok']):,.0f} tok/s)"
        )

        np.savez(
            ckpt_p2,
            W_p2_cls=W_p2_cls, W_p2_wrd=W_p2_wrd,
            p2c_keys=p2["p2c_keys"], p2c_hits=p2["p2c_hits"],
            tr_p2c_cids=p2["tr_p2c_cids"], tr_p2c_ccnt=p2["tr_p2c_ccnt"],
            va_p2c_cids=p2["va_p2c_cids"], va_p2c_ccnt=p2["va_p2c_ccnt"],
            p2w_keys=p2["p2w_keys"], p2w_hits=p2["p2w_hits"], p2w_row_off=p2["p2w_row_off"],
            tr_p2w_cids=p2["tr_p2w_cids"], tr_p2w_ccnt=p2["tr_p2w_ccnt"],
            va_p2w_cids=p2["va_p2w_cids"], va_p2w_ccnt=p2["va_p2w_ccnt"],
            va_p2w_bkeys=p2["va_p2w_bkeys"], va_p2w_bcnt=p2["va_p2w_bcnt"],
        )
        print(f"  Saved Pass-2 checkpoint -> {ckpt_p2}")
        if args.stage in ("pass2", "pass2_b"):
            return
    else:
        ck2 = np.load(ckpt_p2)
        W_p2_cls, W_p2_wrd = ck2["W_p2_cls"], ck2["W_p2_wrd"]
        p2 = {k: ck2[k] for k in ck2.files if k not in ("W_p2_cls", "W_p2_wrd")}
        p2["n_C_p2c"] = len(p2["p2c_keys"])
        p2["n_C_p2w"] = len(p2["p2w_keys"])
        ht2_keys, ht2_vals, ht2_mask = build_ht(lib, p2["p2w_keys"])
        print(f"  Loaded Pass-2 checkpoint <- {ckpt_p2}")

    # ==================================================================================
    # STAGE 3: MATCHED 4 / 8 / 16 MB GLOBAL PRUNING + 1-EPOCH JOINT SPARSE RECALIBRATION
    # ==================================================================================
    budgets_mb = [float(x.strip()) for x in args.budgets.split(",") if x.strip()]
    max_b_kb = max(budgets_mb) * 1024.0
    print(f"\n--- [BUDGETS] Unified Global Magnitude Pruning + 1-Epoch Joint Sparse Recalib ({budgets_mb} MB, overhead={overhead_kb:.1f} KB incl. 64 KB MH) ---")
    t_pl = time.time()
    pool = prepare_v19_prune_pool(
        W_cls, W_mh1, W_cls_st, cls_hits,
        W_wrd, wrd_row_off, wrd_hits, W_mh2, W_wrd_st,
        W_p2_cls, p2["p2c_hits"], W_p2_wrd, p2["p2w_row_off"], p2["p2w_hits"],
        tok_to_cls, tok_to_loc, cls_members,
        max_budget_kb=max_b_kb, overhead_kb=overhead_kb,
    )
    print(f"  Global prune pool prepared in {time.time() - t_pl:.1f}s (top {len(pool['tbl']):,} weights)")

    rng_r = np.random.default_rng(999)
    for b_mb in budgets_mb:
        b_kb = b_mb * 1024.0
        banks, cs_rp, cs_ci, cs_val, tot_kb, nnz_t = prune_v19_from_pool(pool, b_kb, overhead_kb)
        c_rp, c_ci, c_val     = banks[0]
        mh1_rp, mh1_ci, mh1_val = banks[1]
        p2c_rp, p2c_ci, p2c_val = banks[2]
        w_rp, w_ci, w_val     = banks[3]
        mh2_rp, mh2_ci, mh2_val = banks[4]
        ws_rp, ws_ci, ws_val  = banks[5]
        p2w_rp, p2w_ci, p2w_val = banks[6]

        bc_r = bias_cls.copy(); ec_r = w_echo_cls.copy()
        bw_r = bias_wrd.copy(); ew_r = w_echo_wrd.copy()

        sp_pre = {
            "c_rp": c_rp, "c_ci": c_ci, "c_vi8": _q8(c_val),
            "mh1_rp": mh1_rp, "mh1_ci": mh1_ci, "mh1_vi8": _q8(mh1_val),
            "cs_rp": cs_rp, "cs_ci": cs_ci, "cs_vi8": _q8(cs_val),
            "p2c_rp": p2c_rp, "p2c_ci": p2c_ci, "p2c_vi8": _q8(p2c_val),
            "w_rp": w_rp, "w_ci": w_ci, "w_vi8": _q8(w_val),
            "mh2_rp": mh2_rp, "mh2_ci": mh2_ci, "mh2_vi8": _q8(mh2_val),
            "ws_rp": ws_rp, "ws_ci": ws_ci, "ws_vi8": _q8(ws_val),
            "p2w_rp": p2w_rp, "p2w_ci": p2w_ci, "p2w_vi8": _q8(p2w_val),
        }
        r_pre = evaluate_v19(
            lib, va_ids, val_bytes, mh_bits, tok_to_cls, tok_to_loc, cls_off, cls_members, cls_sizes,
            va_cids, va_ccnt, va_wids, va_wcnt, va_bkeys, va_bcnt, ht_keys, ht_vals, ht_mask,
            va_st_bits, va_st_cnt, va_etok, va_ech, va_ecnt,
            bc_r, ec_r, bw_r, ew_r,
            is_sparse=1, has_p2=1, p2_va=p2, ht2=(ht2_keys, ht2_vals, ht2_mask),
            sparse=sp_pre,
        )

        t_rc = time.time()
        perm = rng_r.permutation(N_tr).astype(np.uint32)
        half = N_tr // 2
        p_h1 = np.ascontiguousarray(perm[:half], dtype=np.uint32)
        p_h2 = np.ascontiguousarray(perm[half:], dtype=np.uint32)
        for hi, (p_sub, (sc_s, sw_s, smh_s, sst_s, sp2_s)) in enumerate([
            (p_h1, (3, 3, 1, 1, 1)),
            (p_h2, (1, 1, 1, 1, 1)),
        ]):
            lib.recalib_epoch_v19_sparse(
                len(p_sub), 256, tr_cids.shape[1], tr_wids.shape[1],
                p2["tr_p2c_cids"].shape[1], p2["tr_p2w_cids"].shape[1], E_max,
                _ptr(p_sub, ctypes.c_uint32), _ptr(tr_ids, ctypes.c_uint16), _ptr(mh_bits, ctypes.c_uint8),
                _ptr(tok_to_cls, ctypes.c_uint8), _ptr(tok_to_loc, ctypes.c_uint8), _ptr(cls_off, ctypes.c_uint16),
                _ptr(tr_cids, ctypes.c_uint32), _ptr(tr_ccnt, ctypes.c_uint8),
                _ptr(tr_wids, ctypes.c_uint32), _ptr(tr_wcnt, ctypes.c_uint8),
                _ptr(p2["tr_p2c_cids"], ctypes.c_uint32), _ptr(p2["tr_p2c_ccnt"], ctypes.c_uint8),
                _ptr(p2["tr_p2w_cids"], ctypes.c_uint32), _ptr(p2["tr_p2w_ccnt"], ctypes.c_uint8),
                _ptr(tr_st_bits, ctypes.c_uint8), _ptr(tr_st_cnt, ctypes.c_uint8),
                _ptr(tr_etok, ctypes.c_uint16), _ptr(tr_ech, ctypes.c_uint8), _ptr(tr_ecnt, ctypes.c_uint8),
                _ptr(EXP_LUT_NP, ctypes.c_int32), EXP_LUT_LEN,
                _ptr(c_rp, ctypes.c_uint32), _ptr(c_ci, ctypes.c_uint8), _ptr(c_val, ctypes.c_int16),
                _ptr(mh1_rp, ctypes.c_uint32), _ptr(mh1_ci, ctypes.c_uint8), _ptr(mh1_val, ctypes.c_int16),
                _ptr(cs_rp, ctypes.c_uint32), _ptr(cs_ci, ctypes.c_uint8), _ptr(cs_val, ctypes.c_int16),
                _ptr(p2c_rp, ctypes.c_uint32), _ptr(p2c_ci, ctypes.c_uint8), _ptr(p2c_val, ctypes.c_int16),
                _ptr(bc_r, ctypes.c_int32), _ptr(ec_r, ctypes.c_int32), _ptr(echo_cls_cap, ctypes.c_int32),
                _ptr(w_rp, ctypes.c_uint32), _ptr(w_ci, ctypes.c_uint8), _ptr(w_val, ctypes.c_int16),
                _ptr(mh2_rp, ctypes.c_uint32), _ptr(mh2_ci, ctypes.c_uint8), _ptr(mh2_val, ctypes.c_int16),
                _ptr(ws_rp, ctypes.c_uint32), _ptr(ws_ci, ctypes.c_uint8), _ptr(ws_val, ctypes.c_int16),
                _ptr(p2w_rp, ctypes.c_uint32), _ptr(p2w_ci, ctypes.c_uint8), _ptr(p2w_val, ctypes.c_int16),
                _ptr(bw_r, ctypes.c_int32), _ptr(ew_r, ctypes.c_int32), _ptr(echo_wrd_cap, ctypes.c_int32),
                sc_s, sw_s, smh_s, sst_s, sp2_s, w_clamp, ctypes.c_uint64(int(b_mb * 1000) + 31337 + hi * 997),
            )
        rc_dt = time.time() - t_rc

        sp_dict = {
            "c_rp": c_rp, "c_ci": c_ci, "c_vi8": _q8(c_val),
            "mh1_rp": mh1_rp, "mh1_ci": mh1_ci, "mh1_vi8": _q8(mh1_val),
            "cs_rp": cs_rp, "cs_ci": cs_ci, "cs_vi8": _q8(cs_val),
            "p2c_rp": p2c_rp, "p2c_ci": p2c_ci, "p2c_vi8": _q8(p2c_val),
            "w_rp": w_rp, "w_ci": w_ci, "w_vi8": _q8(w_val),
            "mh2_rp": mh2_rp, "mh2_ci": mh2_ci, "mh2_vi8": _q8(mh2_val),
            "ws_rp": ws_rp, "ws_ci": ws_ci, "ws_vi8": _q8(ws_val),
            "p2w_rp": p2w_rp, "p2w_ci": p2w_ci, "p2w_vi8": _q8(p2w_val),
        }
        r_b = evaluate_v19(
            lib, va_ids, val_bytes, mh_bits, tok_to_cls, tok_to_loc, cls_off, cls_members, cls_sizes,
            va_cids, va_ccnt, va_wids, va_wcnt, va_bkeys, va_bcnt, ht_keys, ht_vals, ht_mask,
            va_st_bits, va_st_cnt, va_etok, va_ech, va_ecnt,
            bc_r, ec_r, bw_r, ew_r,
            is_sparse=1, has_p2=1, p2_va=p2, ht2=(ht2_keys, ht2_vals, ht2_mask),
            sparse=sp_dict,
        )
        p2_share = (nnz_t[1] + nnz_t[2] + nnz_t[4] + nnz_t[6]) / max(1, sum(nnz_t)) * 100.0
        print(
            f"  [<= {b_mb:4.1f} MB int8 + Recalib ({rc_dt:.1f}s)] Exact={tot_kb / 1024.0:.2f} MB | "
            f"Pre={r_pre['bpb_cal']:.3f} -> Val-100KB BPB: {r_b['bpb_cal']:.3f} (nat96={r_b['bpb_96']:.3f} | "
            f"Cls={r_b['bpb_c']:.3f} + Wrd={r_b['bpb_w']:.3f}) | "
            f"Causal T1={r_b['top1']:.2f}% T3={r_b['top3']:.2f}% | "
            f"{r_b['us_tok']:.2f} us/tok ({1e6 / max(1e-3, r_b['us_tok']):,.0f} tok/s) | "
            f"MH+Split share={p2_share:.1f}% (mh1={nnz_t[1]:,}, p2c={nnz_t[2]:,}, mh2={nnz_t[4]:,}, p2w={nnz_t[6]:,})"
        )

    print(f"\nTotal v19 wall time ({args.stage}): {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
