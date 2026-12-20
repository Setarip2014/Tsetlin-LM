#!/usr/bin/env python3
"""
wsp_v34_inspect.py

Weight-Space Programming (WSP) X-Ray & Surgical Patcher for pure-integer `v34++` models.

Strict held-out discipline:
  - `--mode read` inspects ONLY static weights + a held-in training slice (from the
    cached TinyStories train stream), NEVER reading or fitting to validation targets.
  - `--mode edit` applies an explicit, auditable JSON weight-space patch (recording
    exact tensor/parameter edit count), verifies `<= 298 KiB` footprint + reload parity,
    and evaluates BEFORE vs AFTER on the untouched official Val-Full (200,666 B),
    Val-100K (full / H3-only / backbone-only), and 15x80 held-out validation rollouts.

Usage:
  python3 wsp_v34_inspect.py --mode read --ckpt /tmp/ts300k_ckpts/...npz
  python3 wsp_v34_inspect.py --mode edit --ckpt /tmp/ts300k_ckpts/...npz --patch-json patch.json
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cp1_chat_demo import bpe_serialized_bytes, load_cp1_bundle, save_cp1_bundle
from tinystories_300k_bench import (
    DEFAULT_STORY_PROMPTS,
    _bpb_to_ppl,
    _deserialize_bpe,
    _make_reset_mask,
    _prefix_for_bytes,
    format_v34_accounting,
    run_rollouts,
)
from tsetlin_lm_v33_binary import build_sigmoid_lut_q16
from tsetlin_lm_v33_3 import (
    build_exp_lut_q16,
    build_log_sig_lut_q9,
    extract_heldout_prompts,
    score_rollout_metrics,
)
from tsetlin_lm_v34_hybrid import V34HybridModel, v34_row_bytes_i4, v34_row_bytes_mode


# -------------------------------------------------------------------------
# 1. Exact Integer Pack/Unpack & Bit-Exact NumPy Backbone Tracer
# -------------------------------------------------------------------------

def unpack_row_i4_raw_np(p_row: np.ndarray, n: int) -> np.ndarray:
    """Bit-exact replica of C `v34_unpack_row_i4_raw` (block-32 / block-16 / tail)."""
    out = np.empty(n, dtype=np.int8)
    i = 0
    while i + 32 <= n:
        pb = p_row[i >> 1 : (i >> 1) + 16].astype(np.int32)
        out[i : i + 16] = (((pb & 0x0F) ^ 8) - 8).astype(np.int8)
        out[i + 16 : i + 32] = (((pb >> 4) ^ 8) - 8).astype(np.int8)
        i += 32
    while i + 16 <= n:
        pb = p_row[i >> 1 : (i >> 1) + 8].astype(np.int32)
        out[i : i + 8] = (((pb & 0x0F) ^ 8) - 8).astype(np.int8)
        out[i + 8 : i + 16] = (((pb >> 4) ^ 8) - 8).astype(np.int8)
        i += 16
    while i < n:
        u = int(p_row[i >> 1])
        out[i] = np.int8(((u & 0x0F) ^ 8) - 8)
        if i + 1 < n:
            out[i + 1] = np.int8(((u >> 4) ^ 8) - 8)
        i += 2
    return out


def pack_row_i4_raw_np(q_row: np.ndarray) -> np.ndarray:
    """Exact inverse of `unpack_row_i4_raw_np` for signed int4 nibbles in [-7, +7]."""
    q = np.clip(np.asarray(q_row, dtype=np.int32), -7, 7)
    n = len(q)
    out = np.zeros(v34_row_bytes_i4(n), dtype=np.uint8)
    i = 0
    while i + 32 <= n:
        lo = q[i : i + 16] & 0x0F
        hi = q[i + 16 : i + 32] & 0x0F
        out[i >> 1 : (i >> 1) + 16] = (lo | (hi << 4)).astype(np.uint8)
        i += 32
    while i + 16 <= n:
        lo = q[i : i + 8] & 0x0F
        hi = q[i + 8 : i + 16] & 0x0F
        out[i >> 1 : (i >> 1) + 8] = (lo | (hi << 4)).astype(np.uint8)
        i += 16
    while i < n:
        lo = int(q[i]) & 0x0F
        hi = (int(q[i + 1]) & 0x0F) if (i + 1 < n) else 0
        out[i >> 1] = np.uint8(lo | (hi << 4))
        i += 2
    return out


def unpack_rows_i4_raw_2d(p2d: np.ndarray, cols: int) -> np.ndarray:
    flat = p2d.reshape(-1, p2d.shape[-1])
    out = np.empty((flat.shape[0], cols), dtype=np.int8)
    for r in range(flat.shape[0]):
        out[r] = unpack_row_i4_raw_np(flat[r], cols)
    return out.reshape(*p2d.shape[:-1], cols)


def _shr_round_np(x: np.ndarray, sh: int) -> np.ndarray:
    if sh <= 0:
        return x
    h = 1 << (sh - 1)
    return (x + h + np.where(x < 0, -1, 0)) >> sh


def _shr_trunc_np(x: np.ndarray, sh: int) -> np.ndarray:
    if sh <= 0:
        return x
    return np.where(x >= 0, x >> sh, -((-x) >> sh))


def _c_div_trunc_np(num: np.ndarray, den: int) -> np.ndarray:
    return np.where(num >= 0, num // den, -((-num) // den))


def unpack_head_raw(m: V34HybridModel) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return raw integer `(Wc_raw [nc, L, H], Wcs_eff [nc, L], Wf_raw [nf, F, H], Wfs_eff [nf, F])`."""
    L, H, F = m.L, m.H, m.fine_layers
    nc, nf = m.n_coarse, max(1, m.n_fine)
    if m.head_bits == 8:
        return (
            m.Wc_8.reshape(nc, L, H).copy(),
            np.ones((nc, L), dtype=np.int32),
            m.Wf_8[:nf].reshape(nf, F, H).copy(),
            np.ones((nf, F), dtype=np.int32),
        )
    assert m.head_bits == 4, f"WSP exact raw head unpack currently supports head_bits in (4, 8), got {m.head_bits}"
    if m.wc_per_layer:
        rb_h = v34_row_bytes_i4(H)
        wc_r = unpack_rows_i4_raw_2d(m.Wc_4.reshape(nc, L, rb_h), H)
        wf_r = unpack_rows_i4_raw_2d(m.Wf_4[:nf].reshape(nf, F, rb_h), H)
        return wc_r, m.Wcs.astype(np.int32), wf_r, m.Wfs[:nf].astype(np.int32)
    wc_r = unpack_rows_i4_raw_2d(m.Wc_4, m.D_c).reshape(nc, L, H)
    wf_r = unpack_rows_i4_raw_2d(m.Wf_4[:nf], m.D_f).reshape(nf, F, H)
    return (
        wc_r,
        np.repeat(m.Wcs.astype(np.int32)[:, None], L, axis=1),
        wf_r,
        np.repeat(m.Wfs[:nf].astype(np.int32)[:, None], F, axis=1),
    )


def trace_v34_backbone(
    m: V34HybridModel,
    ids: np.ndarray,
    rst: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Bit-exact integer NumPy trace of `v34_mingru_step_eval` (w_bits in {4, 8})."""
    assert m.w_bits in (4, 8), f"trace_v34_backbone supports w_bits in (4, 8), got {m.w_bits}"
    L, H = m.L, m.H
    T = len(ids)
    s_cut = (H - (H >> 2)) if m.use_shift else H
    in_rsh = m.in_rsh

    if m.w_bits == 4:
        # Unpack E_4 scaled to int8 exactly like v34_unpack_row_i4_scaled
        E_raw = unpack_rows_i4_raw_2d(m.E_4, H).astype(np.int32)
        E_i8 = np.clip(_shr_round_np(E_raw * m.Es.astype(np.int32)[:, None], 3), -127, 127).astype(np.int8)
        Wz_raw = unpack_rows_i4_raw_2d(m.Wz_4, H).astype(np.int32)  # [L, H, H]
        Wh_raw = unpack_rows_i4_raw_2d(m.Wh_4, H).astype(np.int32)
        Wzs = m.Wzs.astype(np.int32)
        Whs = m.Whs.astype(np.int32)
        sh_in = in_rsh + 3
    else:
        E_i8 = m.E_8
        Wz_raw = m.Wz_8.astype(np.int32)
        Wh_raw = m.Wh_8.astype(np.int32)
        Wzs = None
        Whs = None
        sh_in = in_rsh

    bz = m.bz_8.astype(np.int32)
    bh = m.bh_8.astype(np.int32)
    gm = m.gm_8.astype(np.int32)
    sig_q8 = m.sig_q8.astype(np.int32)
    tanh_q7 = m.tanh_q7.astype(np.int32)

    h_tr = np.empty((T, L, H), dtype=np.int8)
    z_tr = np.empty((T, L, H), dtype=np.uint16)
    y_tr = np.empty((T, L, H), dtype=np.int8)

    h_st = np.zeros((L, H), dtype=np.int32)
    x_prev = np.zeros((L, H), dtype=np.int32)
    y_cat = np.zeros((L, H), dtype=np.int32)

    for t in range(T):
        if rst is not None and t > 0 and rst[t]:
            h_st.fill(0)
            x_prev.fill(0)
        x_cur = E_i8[int(ids[t])].astype(np.int32)
        for l in range(L):
            if m.use_shift:
                x = np.empty(H, dtype=np.int32)
                x[:s_cut] = x_cur[:s_cut]
                x[s_cut:] = x_prev[l, s_cut:]
                x_prev[l, s_cut:] = x_cur[s_cut:]
            else:
                x = x_cur
            with np.errstate(all="ignore"):
                dk = Wz_raw[l] @ x
                du = Wh_raw[l] @ x
            if Wzs is not None:
                ki = bz[l] + _shr_round_np(dk * Wzs[l], sh_in)
                ui = bh[l] + _shr_round_np(du * Whs[l], sh_in)
            else:
                ki = bz[l] + _shr_round_np(dk, sh_in)
                ui = bh[l] + _shr_round_np(du, sh_in)
            zi = sig_q8[np.clip(ki, -256, 256) + 256]
            vi = tanh_q7[np.clip(ui, -256, 256) + 256]
            raw = (256 - zi) * h_st[l] + zi * vi
            hn = np.clip(_shr_round_np(raw, 8), -127, 127)
            h_st[l] = hn
            ss = int(np.sum(hn.astype(np.int64) * hn.astype(np.int64)))
            rms = max(2, math.isqrt((ss // H) + 4))
            nrm = _c_div_trunc_np(hn * gm[l], rms)
            if m.use_resid and l > 0:
                yl = np.clip(nrm + _shr_trunc_np(y_cat[l - 1], 1), -127, 127)
            else:
                yl = np.clip(nrm, -127, 127)
            y_cat[l] = yl
            h_tr[t, l] = hn.astype(np.int8)
            z_tr[t, l] = zi.astype(np.uint16)
            y_tr[t, l] = yl.astype(np.int8)
            x_cur = yl

    return {"h": h_tr, "z": z_tr, "y": y_tr}


def trace_v34_backbone_batch(
    m: V34HybridModel,
    ids_2d: np.ndarray,
    rst_2d: np.ndarray | None = None,
) -> np.ndarray:
    """Bit-exact batched integer NumPy trace of `v34_mingru_step_eval` returning `y_tr [K, W, L, H]` int8."""
    assert m.w_bits in (4, 8), f"trace_v34_backbone_batch supports w_bits in (4, 8), got {m.w_bits}"
    K, W = ids_2d.shape
    L, H = m.L, m.H
    s_cut = (H - (H >> 2)) if m.use_shift else H
    in_rsh = m.in_rsh

    if m.w_bits == 4:
        E_raw = unpack_rows_i4_raw_2d(m.E_4, H).astype(np.int32)
        E_i8 = np.clip(_shr_round_np(E_raw * m.Es.astype(np.int32)[:, None], 3), -127, 127).astype(np.int8)
        Wz_T = np.ascontiguousarray(unpack_rows_i4_raw_2d(m.Wz_4, H).astype(np.int32).transpose(0, 2, 1))  # [L, H, H]
        Wh_T = np.ascontiguousarray(unpack_rows_i4_raw_2d(m.Wh_4, H).astype(np.int32).transpose(0, 2, 1))
        Wzs = m.Wzs.astype(np.int32)
        Whs = m.Whs.astype(np.int32)
        sh_in = in_rsh + 3
    else:
        E_i8 = m.E_8
        Wz_T = np.ascontiguousarray(m.Wz_8.astype(np.int32).transpose(0, 2, 1))
        Wh_T = np.ascontiguousarray(m.Wh_8.astype(np.int32).transpose(0, 2, 1))
        Wzs = None
        Whs = None
        sh_in = in_rsh

    bz = m.bz_8.astype(np.int32)
    bh = m.bh_8.astype(np.int32)
    gm = m.gm_8.astype(np.int32)
    sig_q8 = m.sig_q8.astype(np.int32)
    tanh_q7 = m.tanh_q7.astype(np.int32)

    y_tr = np.empty((K, W, L, H), dtype=np.int8)
    h_st = np.zeros((K, L, H), dtype=np.int32)
    x_prev = np.zeros((K, L, H), dtype=np.int32)
    y_cat = np.zeros((K, L, H), dtype=np.int32)
    x_buf = np.empty((K, H), dtype=np.int32)
    rms_arr = np.empty((K, 1), dtype=np.int32)

    for t in range(W):
        if rst_2d is not None and t > 0:
            rm = rst_2d[:, t] != 0
            if np.any(rm):
                h_st[rm] = 0
                x_prev[rm] = 0
        x_cur = E_i8[ids_2d[:, t]].astype(np.int32)
        for l in range(L):
            if m.use_shift:
                x_buf[:, :s_cut] = x_cur[:, :s_cut]
                x_buf[:, s_cut:] = x_prev[:, l, s_cut:]
                x_prev[:, l, s_cut:] = x_cur[:, s_cut:]
                x = x_buf
            else:
                x = x_cur
            with np.errstate(all="ignore"):
                dk = x @ Wz_T[l]
                du = x @ Wh_T[l]
            if Wzs is not None:
                ki = bz[l][None, :] + _shr_round_np(dk * Wzs[l][None, :], sh_in)
                ui = bh[l][None, :] + _shr_round_np(du * Whs[l][None, :], sh_in)
            else:
                ki = bz[l][None, :] + _shr_round_np(dk, sh_in)
                ui = bh[l][None, :] + _shr_round_np(du, sh_in)
            zi = sig_q8[np.clip(ki, -256, 256) + 256]
            vi = tanh_q7[np.clip(ui, -256, 256) + 256]
            raw = (256 - zi) * h_st[:, l, :] + zi * vi
            hn = np.clip(_shr_round_np(raw, 8), -127, 127)
            h_st[:, l, :] = hn
            ss = np.sum(hn.astype(np.int64) * hn.astype(np.int64), axis=1)
            for k in range(K):
                rms_arr[k, 0] = max(2, math.isqrt((int(ss[k]) // H) + 4))
            nrm = _c_div_trunc_np(hn * gm[l][None, :], rms_arr)
            if m.use_resid and l > 0:
                yl = np.clip(nrm + _shr_trunc_np(y_cat[:, l - 1, :], 1), -127, 127)
            else:
                yl = np.clip(nrm, -127, 127)
            y_cat[:, l, :] = yl
            y_tr[:, t, l, :] = yl.astype(np.int8)
            x_cur = yl
    return y_tr


def sample_stratified_train_windows(
    tr_mm: np.ndarray, nl_id: int, n_windows: int, win_len: int
) -> tuple[np.ndarray, np.ndarray]:
    """Sample `n_windows` evenly spaced windows across the entire cached train stream (0 val leakage)."""
    N = len(tr_mm)
    max_start = max(1, N - win_len - 1)
    K = max(1, int(n_windows))
    ids_2d = np.empty((K, win_len), dtype=np.uint16)
    rst_2d = np.empty((K, win_len), dtype=np.uint8)
    for k in range(K):
        off = int(((k + 0.5) * max_start) / K)
        off = max(0, min(max_start, off))
        w = np.ascontiguousarray(tr_mm[off : off + win_len], dtype=np.uint16)
        ids_2d[k] = w
        rst_2d[k] = _make_reset_mask(w, nl_id, True)
    return ids_2d, rst_2d


def _eval_hm(
    m: V34HybridModel,
    ids: np.ndarray,
    rst: np.ndarray | None,
    n_bytes: int,
    aux: dict[str, Any],
    attn_win: int = 1024,
    h2_win: int = 128,
    h3_win: int = 1024,
    bench_standalone: bool = False,
    hm_override: int | None = None,
) -> dict[str, Any]:
    """Call `m.eval_stream` with an optional temporary `head_mask` override."""
    old_hm = m.head_mask
    try:
        if hm_override is not None:
            m.head_mask = int(old_hm & hm_override)
        return m.eval_stream(
            ids, rst, n_bytes, aux,
            attn_win=attn_win, h2_win=h2_win, h3_win=h3_win,
            bench_standalone=bench_standalone,
        )
    finally:
        m.head_mask = old_hm


def verify_tracer_parity(m: V34HybridModel, ids: np.ndarray, rst: np.ndarray, aux: dict[str, Any]) -> int:
    """Verify bit-exact `max_abs_diff == 0` between NumPy tracer and C kernel (hm=0)."""
    sub_n = min(128, len(ids))
    sub_ids = np.ascontiguousarray(ids[:sub_n], dtype=np.uint16)
    sub_rst = np.ascontiguousarray(rst[:sub_n], dtype=np.uint8)
    ev = _eval_hm(m, sub_ids, sub_rst, sub_n * 3, aux, bench_standalone=False, hm_override=0)
    tr = trace_v34_backbone(m, sub_ids[:-1], sub_rst[:-1])
    y_tr = tr["y"].astype(np.int32)
    wc_r, wcs, wf_r, wfs = unpack_head_raw(m)
    sc_sh = 3 if m.head_bits == 4 else 0
    max_diff = 0
    pn = m._path_nodes
    pl = m._path_len
    nif = m.node_is_fine
    nbi = m.node_bidx
    for t in range(sub_n - 1):
        yt = int(sub_ids[t + 1])
        dlen = int(pl[yt])
        yc = y_tr[t]
        for d in range(dlen):
            nd = int(pn[yt, d])
            bi = int(nbi[nd])
            if int(nif[nd]):
                yf = yc[m.fine_l0 : m.fine_l0 + m.fine_layers]
                if m.head_bits == 4 and m.wc_per_layer:
                    acc = int(np.sum((wf_r[bi].astype(np.int32) * yf).sum(axis=1) * wfs[bi]))
                elif m.head_bits == 4:
                    acc = int(np.sum(wf_r[bi].astype(np.int32) * yf)) * int(wfs[bi, 0])
                else:
                    acc = int(np.sum(wf_r[bi].astype(np.int32) * yf))
                lv = int(m.bf_8[bi]) + int(_shr_round_np(np.int32(acc), m.rsh_f + sc_sh))
            else:
                if m.head_bits == 4 and m.wc_per_layer:
                    acc = int(np.sum((wc_r[bi].astype(np.int32) * yc).sum(axis=1) * wcs[bi]))
                elif m.head_bits == 4:
                    acc = int(np.sum(wc_r[bi].astype(np.int32) * yc)) * int(wcs[bi, 0])
                else:
                    acc = int(np.sum(wc_r[bi].astype(np.int32) * yc))
                lv = int(m.bc_8[bi]) + int(_shr_round_np(np.int32(acc), m.rsh_c + sc_sh))
            lv = max(-512, min(512, lv))
            diff = abs(lv - int(ev["lo"][t + 1, d]))
            if diff > max_diff:
                max_diff = diff
    return max_diff


# -------------------------------------------------------------------------
# 2. Cached Stream Loaders (Strict Train/Val Separation)
# -------------------------------------------------------------------------

def load_cached_streams(
    cache_dir: Path, bpe_vocab: list[str], V: int, case_tag: str, val_bytes: int
) -> tuple[np.ndarray | None, np.ndarray | None, int, str]:
    """Load matching cached train `.train.u16` (memmap) and val slice from `cache_dir`."""
    pat = f"ts300k_*_v{V}_{case_tag}_*_vb{val_bytes}.meta.npz"
    hits = sorted(cache_dir.glob(pat)) if cache_dir.exists() else []

    def _find_tr(hp: Path) -> Path | None:
        for ext in (".train.u16", ".tr.u16"):
            cand = hp.with_name(hp.name.replace(".meta.npz", ext))
            if cand.exists():
                return cand
        return None

    # Prefer matching caches that have a train stream, largest train stream first (150M > 30M > 10M)
    hits.sort(
        key=lambda p: (
            1 if _find_tr(p) is not None else 0,
            _find_tr(p).stat().st_size if _find_tr(p) is not None else 0,
            p.stat().st_mtime,
        ),
        reverse=True,
    )
    for hp in hits:
        with np.load(hp, allow_pickle=False) as z:
            bpe_c = _deserialize_bpe(z)
            if bpe_c.vocab != bpe_vocab:
                continue
            va_ids = np.ascontiguousarray(z["va_ids"], dtype=np.uint16)
            va_bytes = int(z["va_bytes"])
            tr_path = _find_tr(hp)
            tr_ids = np.memmap(tr_path, dtype=np.uint16, mode="r") if tr_path is not None else None
            return tr_ids, va_ids, va_bytes, hp.name
    return None, None, 0, ""


def subtree_top_tokens(tree: dict[str, Any], vocab: list[str], counts: np.ndarray, node: int, side: int, k: int = 4) -> str:
    """Return top-k most frequent tokens under left (side=0) or right (side=1) child of `node`."""
    cl = tree["child_l"]
    cr = tree["child_r"]
    start = int(cr[node] if side == 1 else cl[node])
    toks: list[int] = []
    stack = [start]
    while stack:
        u = stack.pop()
        if u < 0:
            toks.append(-u - 1)
        else:
            stack.append(int(cl[u]))
            stack.append(int(cr[u]))
    toks.sort(key=lambda t: float(counts[t]), reverse=True)
    return ", ".join(repr(vocab[t]) for t in toks[:k])


# -------------------------------------------------------------------------
# 3. Mode: READ (Mechanistic Weight-Space X-Ray, Strictly Train-Only Data)
# -------------------------------------------------------------------------

def cmd_read(args: argparse.Namespace) -> None:
    ckpt_p = Path(args.ckpt)
    backend, bpe, tree, aux, m, meta = load_cp1_bundle(ckpt_p)
    assert backend == "v34", f"Expected v34 checkpoint, got {backend}"
    assert isinstance(m, V34HybridModel)
    V = len(bpe.vocab)
    vocab = bpe.vocab
    case_tag = str(meta.get("case", "mixed"))
    nl_id = int(aux["nl_id"])
    bpe_b = bpe_serialized_bytes(bpe)
    acct = format_v34_accounting(m, V, tree, bpe_b, args.attn_win, args.h3_win)

    tr_mm, _, _, cname = load_cached_streams(Path(args.cache_dir), vocab, V, case_tag, args.val_bytes)
    assert tr_mm is not None, f"Could not find matching cached train stream in {args.cache_dir}"

    print("=" * 96)
    print(
        f"[WSP READ] {ckpt_p.name} | L={m.L} H={m.H} F={m.fine_layers} fl0={m.fine_l0} cc={m.coarse_cut} "
        f"w{m.w_bits}h{m.head_bits} sh={m.use_shift} sbp={m.spatial_bp} res={m.use_resid} pl={m.wc_per_layer}"
    )
    print(
        f"  Params={m.param_count():,} | Strict={acct['strict_total_bytes']:,} B ({acct['strict_total_bytes']/1024:.2f} KiB) | "
        f"Diag stream: HELD-IN TRAIN ONLY ({cname}, offset={args.diag_offset:,})"
    )
    print("=" * 96)

    # --- SECTION 1: Static Weight & Scale Inventory ---
    print("\n--- [1/5] Static Weight, Scale & Per-Layer Readout Inventory ---")
    L, H = m.L, m.H
    Wz_raw = unpack_rows_i4_raw_2d(m.Wz_4, H) if m.w_bits == 4 else m.Wz_8
    Wh_raw = unpack_rows_i4_raw_2d(m.Wh_4, H) if m.w_bits == 4 else m.Wh_8
    wc_r, wcs, wf_r, wfs = unpack_head_raw(m)
    for l in range(L):
        g = m.gm_8[l].astype(np.int32)
        bz = m.bz_8[l].astype(np.int32)
        bh = m.bh_8[l].astype(np.int32)
        z0 = 100.0 * float(np.mean(Wz_raw[l] == 0))
        h0 = 100.0 * float(np.mean(Wh_raw[l] == 0))
        sc_str = (
            f"Wzs={np.median(m.Wzs[l]):.0f}[{m.Wzs[l].min()}..{m.Wzs[l].max()}] "
            f"Whs={np.median(m.Whs[l]):.0f}[{m.Whs[l].min()}..{m.Whs[l].max()}]"
            if m.w_bits == 4 else "int8"
        )
        wc_sc_med = float(np.median(wcs[:, l]))
        wc_sc_p90 = float(np.percentile(wcs[:, l], 90))
        wc_z0 = 100.0 * float(np.mean(wc_r[:, l, :] == 0))
        print(
            f"  L{l}: gam={np.median(g):4.0f}[{g.min():3d}..{g.max():3d}] (<=12:{int(np.sum(g<=12)):2d}, >=120:{int(np.sum(g>=120)):2d}) | "
            f"bz={np.median(bz):+4.0f}[{bz.min():+4d}..{bz.max():+4d}] bh={np.median(bh):+3.0f}[{bh.min():+4d}..{bh.max():+4d}] | "
            f"{sc_str} zero%={z0:.1f}/{h0:.1f} | Wc_sc={wc_sc_med:.0f}(p90={wc_sc_p90:.0f},z0={wc_z0:.1f}%)"
        )
    print(
        f"  Wf (fl0={m.fine_l0}, F={m.fine_layers}, nf={m.n_fine}): "
        f"Wfs med={np.median(wfs):.0f}[{wfs.min()}..{wfs.max()}] zero%={100.0*float(np.mean(wf_r==0)):.1f}% | "
        f"bc_8=[{m.bc_8.min():+d}..{m.bc_8.max():+d}] bf_8=[{m.bf_8.min():+d}..{m.bf_8.max():+d}]"
    )
    if m.w_bits == 4:
        es = m.Es.astype(np.int32)
        print(f"  TokEmb E_4: Es med={np.median(es):.0f}[{es.min()}..{es.max()}] | lowest-scale toks: "
              + ", ".join(f"{vocab[t]!r}({int(es[t])})" for t in np.argsort(es)[:8]))
    print("  Induction gates wh_8[head, depth 0..MD-1]:")
    hnames = ("H0u", "H0b", "H1 ", "H2 ", "H3 ")
    for hi, hn in enumerate(hnames):
        vals = " ".join(f"{int(v):3d}" for v in m.wh_8[hi, : m.MD].tolist())
        print(f"    {hn}: [{vals}]")

    # --- SECTION 2: Exact Integer Activation Census (Train Slice) ---
    diag_n = min(int(args.diag_toks), len(tr_mm) - int(args.diag_offset) - 1)
    tr_diag = np.ascontiguousarray(tr_mm[args.diag_offset : args.diag_offset + diag_n], dtype=np.uint16)
    tr_rst = _make_reset_mask(tr_diag, nl_id, True)

    pdiff = verify_tracer_parity(m, tr_diag, tr_rst, aux)
    assert pdiff == 0, f"Tracer parity failed: max_abs_diff={pdiff}!"
    t0 = time.perf_counter()
    tr = trace_v34_backbone(m, tr_diag, tr_rst)
    dt_tr = time.perf_counter() - t0
    h_tr = tr["h"].astype(np.float32)  # [T, L, H]
    z_tr = tr["z"].astype(np.float32)  # [T, L, H]
    y_tr = tr["y"].astype(np.float32)  # [T, L, H]

    print(f"\n--- [2/5] Live Neuron Activation Census ({diag_n:,} train toks in {dt_tr:.2f}s, C-parity max_abs_diff=0) ---")
    # Per-unit readout importance in Wc (+ Wf for fine_l0)
    wc_eff = wc_r.astype(np.float32) * (wcs.astype(np.float32)[:, :, None] / (8.0 if m.head_bits == 4 else 1.0))
    unit_imp = np.mean(np.abs(wc_eff), axis=0)  # [L, H]
    wf_eff = wf_r.astype(np.float32) * (wfs.astype(np.float32)[:, :, None] / (8.0 if m.head_bits == 4 else 1.0))
    for k in range(m.fine_layers):
        unit_imp[m.fine_l0 + k] += np.mean(np.abs(wf_eff[:, k, :]), axis=0)

    unit_rows: list[tuple[float, int, int, int, int, float, float, float, float, float]] = []
    for l in range(L):
        std_h = np.std(h_tr[:, l, :], axis=0)
        std_y = np.std(y_tr[:, l, :], axis=0)
        mean_z = np.mean(z_tr[:, l, :], axis=0)
        sat_h = np.mean(np.abs(h_tr[:, l, :]) >= 120.0, axis=0)
        n_dead = int(np.sum((std_h < 8.0) | (m.gm_8[l] <= 12)))
        n_slow = int(np.sum(mean_z < 16.0))
        n_fast = int(np.sum(mean_z > 240.0))
        n_sat = int(np.sum(sat_h > 0.50))
        print(
            f"  L{l}: std(h) med={np.median(std_h):5.1f}[{std_h.min():4.1f}..{std_h.max():5.1f}] | "
            f"std(y) med={np.median(std_y):5.1f} | mean(z/256) med={np.median(mean_z)/256:.2f}[{mean_z.min()/256:.2f}..{mean_z.max()/256:.2f}] | "
            f"dead={n_dead:2d} slow(z<.06)={n_slow:2d} fast(z>.94)={n_fast:2d} sat(|h|>=120)={n_sat:2d}"
        )
        for i in range(H):
            score_dead = float(std_h[i]) * (float(m.gm_8[l, i]) / 64.0)
            unit_rows.append((
                score_dead, l, i, int(m.gm_8[l, i]), int(m.bz_8[l, i]),
                float(mean_z[i]), float(std_h[i]), float(std_y[i]), float(sat_h[i]), float(unit_imp[l, i]),
            ))
    unit_rows.sort(key=lambda r: r[0])
    print("  Lowest-activity / most-collapsed units (l, i):")
    for sc_d, l, i, g, bzv, mz, sh, sy, sat, imp in unit_rows[:12]:
        print(f"    (L{l}, u{i:3d}): gam={g:3d} bz={bzv:+4d} mean_z={mz:5.1f} std_h={sh:5.1f} std_y={sy:5.1f} sat={100*sat:4.1f}% head_imp={imp:.2f}")

    # --- SECTION 3: Quote-Balance (") Circuit X-Ray ---
    print("\n--- [3/5] Quote-Balance (\") Circuit X-Ray ---")
    q_toks = [t for t, s in enumerate(vocab) if '"' in s]
    tr_counts = np.bincount(tr_diag, minlength=V)
    q_toks.sort(key=lambda t: int(tr_counts[t]), reverse=True)
    print("  Quote-containing vocab tokens (top 8 by train diag freq):")
    for t in q_toks[:8]:
        dlen = int(m._path_len[t])
        path_s = " ".join(f"n{int(m._path_nodes[t, d])}({int(m._path_bits[t, d])})" for d in range(dlen))
        print(f"    id={t:3d} {vocab[t]!r:8s} cnt={int(tr_counts[t]):4d} | path: {path_s}")

    # Track exact in_quote state AFTER consuming token t (resetting on doc boundary)
    in_q = np.zeros(diag_n, dtype=np.float32)
    cur_q = 0
    for t in range(diag_n):
        if tr_rst[t]:
            cur_q = 0
        s = vocab[int(tr_diag[t])]
        if s.count('"') & 1:
            cur_q ^= 1
        in_q[t] = float(cur_q)
    q_rate = float(np.mean(in_q))
    print(f"  Train diag in_quote fraction = {100.0*q_rate:.1f}% (n_in={int(in_q.sum())}/{diag_n})")
    if 0.01 < q_rate < 0.99:
        iq_c = in_q - q_rate
        iq_n = float(np.linalg.norm(iq_c)) + 1e-8
        q_corrs: list[tuple[float, int, int, float, float, float]] = []
        for l in range(L):
            yc = y_tr[:, l, :] - np.mean(y_tr[:, l, :], axis=0, keepdims=True)
            yn = np.linalg.norm(yc, axis=0) + 1e-8
            with np.errstate(all="ignore"):
                cs = (iq_c @ yc) / (iq_n * yn)
            for i in range(H):
                q_corrs.append((
                    float(cs[i]), l, i,
                    float(np.mean(y_tr[in_q > 0.5, l, i])),
                    float(np.mean(y_tr[in_q < 0.5, l, i])),
                    float(np.mean(z_tr[:, l, i])),
                ))
        q_corrs.sort(key=lambda r: abs(r[0]), reverse=True)
        print("  Top-10 Quote-State Tracking Neurons (corr with in_quote):")
        top_q_units = q_corrs[:10]
        for c, l, i, m_in, m_out, mz in top_q_units:
            print(
                f"    (L{l}, u{i:3d}): corr={c:+.3f} | y(inQ)={m_in:+6.1f} vs y(outQ)={m_out:+6.1f} | "
                f"mean_z={mz:5.1f} bz={int(m.bz_8[l, i]):+4d} gam={int(m.gm_8[l, i]):3d}"
            )
        # Inspect exact SemFreq head weights from Top-5 quote neurons onto top-2 quote token paths
        for qt in q_toks[:2]:
            print(f"  Quote token {vocab[qt]!r} (id={qt}, cnt={int(tr_counts[qt])}) tree path weights from top-5 quote neurons:")
            for d in range(int(m._path_len[qt])):
                nd = int(m._path_nodes[qt, d])
                bit = int(m._path_bits[qt, d])
                isf = int(m.node_is_fine[nd])
                bi = int(m.node_bidx[nd])
                bval = int(m.bf_8[bi] if isf else m.bc_8[bi])
                w_parts = []
                for c, l, i, _, _, _ in top_q_units[:5]:
                    if isf:
                        if m.fine_l0 <= l < m.fine_l0 + m.fine_layers:
                            kl = l - m.fine_l0
                            w_parts.append(f"L{l}u{i}:{int(wf_r[bi, kl, i]):+d}*sc{int(wfs[bi, kl])}")
                    else:
                        w_parts.append(f"L{l}u{i}:{int(wc_r[bi, l, i]):+d}*sc{int(wcs[bi, l])}")
                print(f"    d={d:2d} nd={nd:3d}({'F' if isf else 'C'}{bi:3d}) bit={bit} b={bval:+4d} | " + " ".join(w_parts))

    # --- SECTION 4: Greedy 4-Gram Loop Circuit X-Ray (Held-In Train Prefixes!) ---
    print("\n--- [4/5] Greedy 4-Gram Loop Circuit X-Ray (24 Held-In Train Prefixes, gen_hm=8) ---")
    sig, lsig, elut = build_sigmoid_lut_q16(), build_log_sig_lut_q9(), build_exp_lut_q16()
    tr_pool = np.ascontiguousarray(tr_mm[args.diag_offset + diag_n : args.diag_offset + diag_n + 65536], dtype=np.uint16)
    tr_prompts = extract_heldout_prompts(tr_pool, vocab, n_prompts=24, prompt_len=32, start_lo=0)
    is_glue = (aux["is_content"] == 0).astype(np.uint8)
    out_g, us_g = m.generate_batch(
        tr_prompts, aux, sig, lsig, elut,
        gen_len=80, top_k=1, beam_w=16, no_repeat_ngram=0,
        attn_win=args.attn_win, h2_win=args.h2_win, h3_win=args.h3_win, h3_scale=64,
        seed=7100, gen_head_mask=8,
    )
    out_noh, _ = m.generate_batch(
        tr_prompts, aux, sig, lsig, elut,
        gen_len=80, top_k=1, beam_w=16, no_repeat_ngram=0,
        attn_win=args.attn_win, h2_win=args.h2_win, h3_win=args.h3_win, h3_scale=64,
        seed=7100, gen_head_mask=0,
    )
    ms_h3 = [score_rollout_metrics(p, row.tolist(), vocab, None, is_glue) for p, row in zip(tr_prompts, out_g)]
    ms_noh = [score_rollout_metrics(p, row.tolist(), vocab, None, is_glue) for p, row in zip(tr_prompts, out_noh)]
    print(
        f"  Train-prefix greedy (hm=8, {us_g:.1f} us/tok): "
        f"4g-Loop={100*np.mean([x['loop_4g_rate'] for x in ms_h3]):5.1f}% "
        f"ZeroLoop={100*np.mean([x['zero_4g_loop'] for x in ms_h3]):5.1f}% "
        f"QuoteBal={100*np.mean([x['quote_bal'] for x in ms_h3]):5.1f}%"
    )
    print(
        f"  Train-prefix greedy (hm=0, backbone-only):    "
        f"4g-Loop={100*np.mean([x['loop_4g_rate'] for x in ms_noh]):5.1f}% "
        f"ZeroLoop={100*np.mean([x['zero_4g_loop'] for x in ms_noh]):5.1f}% "
        f"QuoteBal={100*np.mean([x['quote_bal'] for x in ms_noh]):5.1f}%"
    )

    # Trace exact backbone states across the 24 greedy trajectories and separate looping vs normal steps
    h_loop_list, h_norm_list = [], []
    z_loop_list, z_norm_list = [], []
    dh_loop_list, dh_norm_list = [], []
    h3_boost_loop, h3_boost_norm = [], []
    shown_loops = 0
    for pi, (pr, gen_row) in enumerate(zip(tr_prompts, out_g)):
        seq = np.concatenate([pr, gen_row]).astype(np.uint16)
        rst0 = np.zeros(len(seq), dtype=np.uint8)
        tr_s = trace_v34_backbone(m, seq, rst0)
        # Also compare C logits with hm=8 vs hm=0 to measure exact H3 boost on emitted tokens!
        ev8 = _eval_hm(m, seq, rst0, len(seq) * 3, aux, attn_win=args.attn_win, h2_win=args.h2_win, h3_win=args.h3_win, bench_standalone=False, hm_override=8)
        ev0 = _eval_hm(m, seq, rst0, len(seq) * 3, aux, attn_win=args.attn_win, h2_win=args.h2_win, h3_win=args.h3_win, bench_standalone=False, hm_override=0)
        seen4: set[tuple[int, int, int, int]] = set()
        plen = len(pr)
        toks = seq.tolist()
        for k in range(3, plen):
            seen4.add((toks[k - 3], toks[k - 2], toks[k - 1], toks[k]))
        loop_flags = []
        for gpos in range(len(gen_row)):
            idx = plen + gpos
            ng = (toks[idx - 3], toks[idx - 2], toks[idx - 1], toks[idx])
            is_lp = ng in seen4
            seen4.add(ng)
            loop_flags.append(is_lp)
            h_cur = tr_s["h"][idx - 1].astype(np.float32)
            h_prv = tr_s["h"][idx - 2].astype(np.float32)
            z_cur = tr_s["z"][idx - 1].astype(np.float32)
            dh = np.abs(h_cur - h_prv)
            # Signed H3 contribution in direction of emitted token's path bits (lo[idx] predicts toks[idx])
            yt = toks[idx]
            dlen = int(m._path_len[yt])
            bits_sign = np.where(m._path_bits[yt, :dlen] > 0, 1.0, -1.0)
            h3_delta = float(np.sum((ev8["lo"][idx, :dlen] - ev0["lo"][idx, :dlen]) * bits_sign)) / 64.0
            if is_lp:
                h_loop_list.append(np.abs(h_cur))
                z_loop_list.append(z_cur)
                dh_loop_list.append(dh)
                h3_boost_loop.append(h3_delta)
            else:
                h_norm_list.append(np.abs(h_cur))
                z_norm_list.append(z_cur)
                dh_norm_list.append(dh)
                h3_boost_norm.append(h3_delta)
        if sum(loop_flags) >= 12 and shown_loops < 3:
            shown_loops += 1
            txt = "".join(vocab[t] for t in gen_row.tolist()).replace("\n", "\\n")
            print(f"  Loop example #{shown_loops} ({sum(loop_flags)}/80 loop toks): {txt[:180]!r}")

    if h_loop_list and h_norm_list:
        h_lp = np.mean(h_loop_list, axis=0)
        h_nm = np.mean(h_norm_list, axis=0)
        z_lp = np.mean(z_loop_list, axis=0)
        z_nm = np.mean(z_norm_list, axis=0)
        dh_lp = np.mean(dh_loop_list, axis=0)
        dh_nm = np.mean(dh_norm_list, axis=0)
        print(
            f"  H3 signed logit boost (nats) on emitted token: "
            f"during LOOP = {np.mean(h3_boost_loop):+.3f} vs NORMAL = {np.mean(h3_boost_norm):+.3f} "
            f"(diff = {np.mean(h3_boost_loop) - np.mean(h3_boost_norm):+.3f} nats!)"
        )
        # Neurons with biggest freeze (low dh_loop / dh_norm) or biggest |h| elevation during loops
        freeze_rows = []
        for l in range(L):
            for i in range(H):
                if dh_nm[l, i] < 2.0:
                    continue
                ratio = float(dh_lp[l, i] / (dh_nm[l, i] + 1e-6))
                elev = float(h_lp[l, i] - h_nm[l, i])
                freeze_rows.append((ratio, elev, l, i, float(dh_lp[l, i]), float(dh_nm[l, i]), float(z_lp[l, i]), float(z_nm[l, i])))
        freeze_rows.sort(key=lambda r: r[0])
        print("  Top-10 Most-Frozen Neurons During Loops (smallest |dh|_loop / |dh|_norm):")
        for rat, elev, l, i, dlp, dnm, zlp, znm in freeze_rows[:10]:
            print(
                f"    (L{l}, u{i:3d}): dh_ratio={rat:.2f} (dh {dnm:4.1f}->{dlp:4.1f}) | "
                f"|h|_diff={elev:+5.1f} | z {znm:5.1f}->{zlp:5.1f} | bz={int(m.bz_8[l,i]):+4d} gam={int(m.gm_8[l,i]):3d}"
            )

    # --- SECTION 5: SemFreq Tree Node Loss & Bias Calibration X-Ray (16k Train Toks) ---
    cal_n = min(int(args.cal_toks), len(tr_mm) - int(args.diag_offset) - 1)
    tr_cal = np.ascontiguousarray(tr_mm[args.diag_offset : args.diag_offset + cal_n], dtype=np.uint16)
    tr_cal_rst = _make_reset_mask(tr_cal, nl_id, True)
    cal_bytes = sum(len(vocab[int(t)].encode("utf-8")) for t in tr_cal.tolist())
    ev_c = m.eval_stream(
        tr_cal, tr_cal_rst, cal_bytes, aux,
        attn_win=args.attn_win, h2_win=args.h2_win, h3_win=args.h3_win, bench_standalone=False,
    )
    vi = ev_c["valid_idx"]
    lo = ev_c["lo"][vi].astype(np.float64) / 64.0  # [N_valid, MD]
    tgts = tr_cal[vi].astype(np.int32)
    nn = m.n_nodes
    nd_cnt = np.zeros(nn, dtype=np.int64)
    nd_bits = np.zeros(nn, dtype=np.float64)
    nd_err = np.zeros(nn, dtype=np.float64)
    nd_var = np.zeros(nn, dtype=np.float64)
    pl_arr = m._path_len[tgts]
    pn_arr = m._path_nodes[tgts]
    pb_arr = m._path_bits[tgts]
    for d in range(m.MD):
        mask = d < pl_arr
        if not np.any(mask):
            continue
        nds = pn_arr[mask, d]
        bits = pb_arr[mask, d].astype(np.float64)
        x = np.clip(lo[mask, d], -20.0, 20.0)
        p1 = 1.0 / (1.0 + np.exp(-x))
        # Exact binary CE in bits
        nll = np.logaddexp(0.0, np.where(bits > 0.5, -x, x)) / math.log(2.0)
        np.add.at(nd_cnt, nds, 1)
        np.add.at(nd_bits, nds, nll)
        np.add.at(nd_err, nds, bits - p1)
        np.add.at(nd_var, nds, p1 * (1.0 - p1))

    tot_bits = float(nd_bits.sum())
    cal_counts = np.bincount(tr_cal, minlength=V)
    print(f"\n--- [5/5] SemFreq Tree Node Loss & Bias Residual X-Ray ({cal_n:,} train toks, train BPB={ev_c['bpb_nat64']:.4f}) ---")
    # Compute 1-step Newton bias shift (in Q0 integer logit units = 64 * delta_nat)
    est_save_bits = 0.0
    bias_rows = []
    for nd in range(nn):
        if nd_cnt[nd] < 50 or nd_var[nd] < 5.0:
            continue
        delta_nat = float(nd_err[nd] / nd_var[nd])
        delta_i = int(round(delta_nat * 64.0))
        gain_bits = 0.5 * float(nd_err[nd] * delta_nat) / math.log(2.0)
        if abs(delta_i) >= 2:
            est_save_bits += gain_bits
        bias_rows.append((gain_bits, delta_i, nd, int(nd_cnt[nd]), float(nd_bits[nd]), float(nd_err[nd] / nd_cnt[nd])))
    print(f"  Estimated train BPB gain from pure integer bias calibration = -{est_save_bits / cal_bytes:.5f} BPB")
    top_loss = np.argsort(-nd_bits)[:12]
    print("  Top-12 Highest-Cost SemFreq Nodes (by % of total BPB):")
    for nd in top_loss.tolist():
        isf = int(m.node_is_fine[nd])
        bi = int(m.node_bidx[nd])
        bval = int(m.bf_8[bi] if isf else m.bc_8[bi])
        d_i = int(round((nd_err[nd] / max(nd_var[nd], 1.0)) * 64.0))
        lt = subtree_top_tokens(tree, vocab, cal_counts, nd, 0, k=3)
        rt = subtree_top_tokens(tree, vocab, cal_counts, nd, 1, k=3)
        print(
            f"    nd={nd:3d}({'F' if isf else 'C'}{bi:3d}) cnt={int(nd_cnt[nd]):5d} share={100*nd_bits[nd]/tot_bits:4.2f}% "
            f"b={bval:+4d} d_b={d_i:+3d} | L:[{lt}] vs R:[{rt}]"
        )
    bias_rows.sort(key=lambda r: r[0], reverse=True)
    print("  Top-10 Most-Miscalibrated Nodes (largest Newton bias gain):")
    for gb, di, nd, cnt, nb, merr in bias_rows[:10]:
        isf = int(m.node_is_fine[nd])
        bi = int(m.node_bidx[nd])
        bval = int(m.bf_8[bi] if isf else m.bc_8[bi])
        lt = subtree_top_tokens(tree, vocab, cal_counts, nd, 0, k=2)
        rt = subtree_top_tokens(tree, vocab, cal_counts, nd, 1, k=2)
        print(
            f"    nd={nd:3d}({'F' if isf else 'C'}{bi:3d}) cnt={cnt:5d} b={bval:+4d} -> {bval+di:+4d} (d={di:+3d}) "
            f"m_err={merr:+.3f} save={gb/cal_bytes:.5f} BPB | L:[{lt}] vs R:[{rt}]"
        )


# -------------------------------------------------------------------------
# 4. Mode: EDIT (Declarative Surgical Weight-Space Patcher + Held-Out Eval)
# -------------------------------------------------------------------------

def _nll_bits_i32(lo_i32: np.ndarray, y_f64: np.ndarray) -> float:
    x = lo_i32.astype(np.float64) / 64.0
    return float(np.sum(np.logaddexp(0.0, np.where(y_f64 > 0.5, -x, x))) / math.log(2.0))


def _solve_node_convex_newton(
    D_i32: np.ndarray,
    b0: int,
    s0_i32: np.ndarray,
    hoff_i32: np.ndarray,
    y_f64: np.ndarray,
    rsh: int,
    fit_scales: bool,
    prior_b: float,
    prior_s: float,
    max_db: int,
    max_ds: int,
    max_scale: int,
    min_gain_bits: float,
) -> tuple[int, np.ndarray, float]:
    """Strictly convex L2-shrunk Newton solver for exact integer `(b, s_0..s_{M-1})` on one SemFreq node."""
    shift = rsh + 3
    alpha = 1.0 / (64.0 * float(1 << shift))
    M = len(s0_i32)
    base_0 = b0 + _shr_round_np((D_i32 * s0_i32[None, :]).sum(axis=1), shift)
    tot_0 = np.clip(base_0 + hoff_i32, -512, 512)
    nll_0 = _nll_bits_i32(tot_0, y_f64)

    N = len(y_f64)
    if fit_scales:
        X = np.empty((N, 1 + M), dtype=np.float64)
        X[:, 0] = 1.0
        X[:, 1:] = D_i32.astype(np.float64) * (s0_i32.astype(np.float64)[None, :] * alpha)
        lam = np.array([prior_b] + [prior_s] * M, dtype=np.float64)
    else:
        X = np.ones((N, 1), dtype=np.float64)
        lam = np.array([prior_b], dtype=np.float64)

    l0 = (base_0 + hoff_i32).astype(np.float64) / 64.0
    theta = np.zeros(X.shape[1], dtype=np.float64)

    def _obj(th: np.ndarray) -> float:
        with np.errstate(all="ignore"):
            z = np.clip(l0 + (X @ th), -20.0, 20.0)
        ce = float(np.sum(np.logaddexp(0.0, np.where(y_f64 > 0.5, -z, z))))
        return ce + 0.5 * float(np.sum(lam * th * th))

    cur_obj = _obj(theta)
    for _ in range(8):
        with np.errstate(all="ignore"):
            z = np.clip(l0 + (X @ theta), -20.0, 20.0)
            p = 1.0 / (1.0 + np.exp(-z))
            w = np.maximum(p * (1.0 - p), 1e-6)
            grad = (X.T @ (p - y_f64)) + lam * theta
            hess = ((X.T * w[None, :]) @ X) + np.diag(lam)
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            break
        if (not np.all(np.isfinite(step))) or float(np.max(np.abs(step))) < 1e-5:
            break
        alpha_ls = 1.0
        accepted = False
        for _ls in range(6):
            cand = theta - alpha_ls * step
            co = _obj(cand)
            if math.isfinite(co) and co <= cur_obj + 1e-9:
                theta = cand
                cur_obj = co
                accepted = True
                break
            alpha_ls *= 0.5
        if not accepted:
            break

    b_new = int(np.clip(b0 + int(round(64.0 * float(theta[0]))), max(-512, b0 - max_db), min(512, b0 + max_db)))
    s_new = s0_i32.copy()
    if fit_scales:
        for l in range(M):
            s_lo = max(1, int(s0_i32[l]) - max_ds)
            s_hi = min(max_scale, int(s0_i32[l]) + max_ds)
            s_new[l] = int(np.clip(int(round(float(s0_i32[l]) * (1.0 + float(theta[1 + l])))), s_lo, s_hi))

    if b_new == b0 and np.array_equal(s_new, s0_i32):
        return b0, s0_i32, 0.0

    base_1 = b_new + _shr_round_np((D_i32 * s_new[None, :]).sum(axis=1), shift)
    tot_1 = np.clip(base_1 + hoff_i32, -512, 512)
    nll_1 = _nll_bits_i32(tot_1, y_f64)
    gain_bits = nll_0 - nll_1
    if gain_bits < min_gain_bits:
        return b0, s0_i32, 0.0
    return b_new, s_new, gain_bits


def _polish_node_nibbles_gptq(
    y_flat: np.ndarray,
    pos: np.ndarray,
    l0: int,
    M_ly: int,
    W_minus_1: int,
    q0: np.ndarray,
    D_init: np.ndarray,
    b_init: int,
    s_init: np.ndarray,
    hoff: np.ndarray,
    y_f64: np.ndarray,
    rsh: int,
    fit_scales: bool,
    prior_b: float,
    prior_s: float,
    max_db: int,
    max_ds: int,
    max_scale: int,
    n_passes: int,
    max_dq: int,
    lam_q: float,
    min_coord_nats: float,
    cv_min_bits: float,
    min_gain_bits: float,
) -> tuple[np.ndarray, int, np.ndarray, float, float, int]:
    """Held-in CV-guarded exact discrete int4 nibble Gauss-Seidel / GPTQ coordinate descent on one SemFreq node."""
    H = q0.shape[1]
    D_dim = M_ly * H
    shift = rsh + 3
    win_id = pos // W_minus_1
    chk_mask = (win_id & 3) == 3
    fit_mask = ~chk_mask
    n_fit = int(np.sum(fit_mask))
    n_chk = int(np.sum(chk_mask))
    if n_fit < 400 or n_chk < 100:
        return q0, b_init, s_init, 0.0, 0.0, 0

    fit_idx = np.nonzero(fit_mask)[0]
    q_ref = q0.reshape(-1).astype(np.int32)
    q_cur = q0.copy()
    b_cur = int(b_init)
    s_cur = s_init.astype(np.int32).copy()
    D_cur = D_init

    base_cur = b_cur + _shr_round_np((D_cur * s_cur[None, :]).sum(axis=1), shift)
    tot_cur = np.clip(base_cur + hoff, -512, 512)
    nll_fit_cur = _nll_bits_i32(tot_cur[fit_mask], y_f64[fit_mask])
    nll_chk_cur = _nll_bits_i32(tot_cur[chk_mask], y_f64[chk_mask])
    tot_fit_gain = 0.0
    tot_chk_gain = 0.0

    for _p in range(max(1, int(n_passes))):
        c_flat = np.repeat(s_cur.astype(np.float64) / (64.0 * float(1 << shift)), H)
        g_raw = np.zeros(D_dim, dtype=np.float64)
        A_raw = np.zeros((D_dim, D_dim), dtype=np.float64)
        for cs in range(0, n_fit, 16384):
            sl = fit_idx[cs : cs + 16384]
            Y_f32 = y_flat[pos[sl], l0 : l0 + M_ly, :].reshape(len(sl), D_dim).astype(np.float32)
            z = tot_cur[sl].astype(np.float64) / 64.0
            prob = 1.0 / (1.0 + np.exp(-z))
            res = (prob - y_f64[sl]).astype(np.float32)
            sw = np.sqrt(np.maximum(prob * (1.0 - prob), 1e-6)).astype(np.float32)
            with np.errstate(all="ignore"):
                g_raw += (Y_f32.T @ res).astype(np.float64)
                Yw = Y_f32 * sw[:, None]
                A_raw += (Yw.T @ Yw).astype(np.float64)

        g = g_raw * c_flat
        A = A_raw * (c_flat[:, None] * c_flat[None, :])
        diag_A = np.diag(A).copy()

        q_flat = q_cur.reshape(-1).astype(np.int32).copy()
        dq_ref = (q_flat - q_ref).astype(np.float64)
        grad_cur = g.copy()

        for _sw in range(4):
            eff_g = grad_cur + lam_q * dq_ref
            prio = np.abs(eff_g) / np.sqrt(diag_A + lam_q + 1e-12)
            order = np.argsort(-prio)
            sw_flips = 0
            for j in order.tolist():
                gj = float(grad_cur[j]) + lam_q * float(dq_ref[j])
                aj = float(diag_A[j]) + lam_q
                step = -gj / aj
                q_lo = max(-7, int(q_ref[j]) - max_dq)
                q_hi = min(7, int(q_ref[j]) + max_dq)
                q_new = int(np.clip(int(round(float(q_flat[j]) + step)), q_lo, q_hi))
                d = q_new - int(q_flat[j])
                if d == 0:
                    continue
                dec_nats = -(gj * float(d) + 0.5 * aj * float(d * d))
                if dec_nats > min_coord_nats:
                    q_flat[j] = q_new
                    dq_ref[j] += float(d)
                    grad_cur += A[:, j] * float(d)
                    sw_flips += 1
            if sw_flips == 0:
                break

        if np.array_equal(q_flat, q_cur.reshape(-1)):
            break

        q_cand = q_flat.reshape(M_ly, H).astype(np.int8)
        cnt = len(pos)
        D_cand = np.empty((cnt, M_ly), dtype=np.int32)
        for cs in range(0, cnt, 32768):
            ce = min(cnt, cs + 32768)
            p_sl = pos[cs:ce]
            with np.errstate(all="ignore"):
                for k in range(M_ly):
                    D_cand[cs:ce, k] = y_flat[p_sl, l0 + k, :].astype(np.int32) @ q_cand[k].astype(np.int32)

        b_cand, s_cand, _ = _solve_node_convex_newton(
            D_cand[fit_mask], b_cur, s_cur, hoff[fit_mask], y_f64[fit_mask], rsh,
            fit_scales=fit_scales, prior_b=prior_b, prior_s=prior_s,
            max_db=max_db, max_ds=max_ds, max_scale=max_scale,
            min_gain_bits=0.0,
        )
        base_cand = b_cand + _shr_round_np((D_cand * s_cand[None, :]).sum(axis=1), shift)
        tot_cand = np.clip(base_cand + hoff, -512, 512)
        nll_fit_1 = _nll_bits_i32(tot_cand[fit_mask], y_f64[fit_mask])
        nll_chk_1 = _nll_bits_i32(tot_cand[chk_mask], y_f64[chk_mask])
        dg_fit = nll_fit_cur - nll_fit_1
        dg_chk = nll_chk_cur - nll_chk_1
        if dg_fit >= min_gain_bits and dg_chk >= cv_min_bits:
            q_cur = q_cand
            b_cur = b_cand
            s_cur = s_cand
            D_cur = D_cand
            tot_cur = tot_cand
            nll_fit_cur = nll_fit_1
            nll_chk_cur = nll_chk_1
            tot_fit_gain += dg_fit
            tot_chk_gain += dg_chk
        else:
            break

    n_flipped = int(np.sum(q_cur != q0))
    return q_cur, b_cur, s_cur, tot_fit_gain, tot_chk_gain, n_flipped


def apply_wsp_patch(
    m: V34HybridModel,
    ops: list[dict[str, Any]],
    tr_cal: np.ndarray | None = None,
    tr_cal_rst: np.ndarray | None = None,
    aux: dict[str, Any] | None = None,
    vocab: list[str] | None = None,
    attn_win: int = 1024,
    h2_win: int = 128,
    h3_win: int = 1024,
    tr_mm: np.ndarray | None = None,
    nl_id: int = 0,
) -> tuple[int, list[str]]:
    """Apply explicit integer WSP operations in place. Returns `(n_params_edited, log_lines)`."""
    edited = 0
    logs: list[str] = []
    H = m.H
    rb_h = v34_row_bytes_i4(H)

    for idx, op in enumerate(ops):
        kind = str(op["op"])
        if kind == "set_wh_gate":
            h = int(op["head"])
            depths = [int(d) for d in op["depths"]]
            val = int(np.clip(int(op["value"]), 0, 256))
            for d in depths:
                if 0 <= d < m.MD:
                    m.wh_8[h, d] = val
                    edited += 1
            logs.append(f"  [{idx}] set_wh_gate head={h} depths={depths} -> {val}")
        elif kind == "scale_wh_gate":
            h = int(op["head"])
            depths = [int(d) for d in op.get("depths", list(range(m.MD)))]
            num, den = int(op["num"]), int(op["den"])
            for d in depths:
                if 0 <= d < m.MD:
                    old = int(m.wh_8[h, d])
                    m.wh_8[h, d] = int(np.clip((old * num + (den >> 1)) // den, 0, 256))
                    edited += 1
            logs.append(f"  [{idx}] scale_wh_gate head={h} depths={len(depths)} * {num}/{den}")
        elif kind == "add_bc":
            bi = int(op["bidx"])
            delta = int(op["delta"])
            old = int(m.bc_8[bi])
            m.bc_8[bi] = int(np.clip(old + delta, -512, 512))
            edited += 1
            logs.append(f"  [{idx}] add_bc[{bi}]: {old} -> {int(m.bc_8[bi])}")
        elif kind == "add_bf":
            bi = int(op["bidx"])
            delta = int(op["delta"])
            old = int(m.bf_8[bi])
            m.bf_8[bi] = int(np.clip(old + delta, -512, 512))
            edited += 1
            logs.append(f"  [{idx}] add_bf[{bi}]: {old} -> {int(m.bf_8[bi])}")
        elif kind == "add_bz":
            l, u, delta = int(op["layer"]), int(op["unit"]), int(op["delta"])
            old = int(m.bz_8[l, u])
            m.bz_8[l, u] = int(np.clip(old + delta, -512, 512))
            edited += 1
            logs.append(f"  [{idx}] add_bz[L{l}, u{u}]: {old} -> {int(m.bz_8[l, u])}")
        elif kind == "set_bz":
            l, u, val = int(op["layer"]), int(op["unit"]), int(op["value"])
            old = int(m.bz_8[l, u])
            m.bz_8[l, u] = int(np.clip(val, -512, 512))
            edited += 1
            logs.append(f"  [{idx}] set_bz[L{l}, u{u}]: {old} -> {int(m.bz_8[l, u])}")
        elif kind == "add_bh":
            l, u, delta = int(op["layer"]), int(op["unit"]), int(op["delta"])
            old = int(m.bh_8[l, u])
            m.bh_8[l, u] = int(np.clip(old + delta, -512, 512))
            edited += 1
            logs.append(f"  [{idx}] add_bh[L{l}, u{u}]: {old} -> {int(m.bh_8[l, u])}")
        elif kind == "set_gam":
            l, u, val = int(op["layer"]), int(op["unit"]), int(op["value"])
            old = int(m.gm_8[l, u])
            m.gm_8[l, u] = np.int8(np.clip(val, 8, 127))
            edited += 1
            logs.append(f"  [{idx}] set_gam[L{l}, u{u}]: {old} -> {int(m.gm_8[l, u])}")
        elif kind == "scale_gam":
            l, u, num, den = int(op["layer"]), int(op["unit"]), int(op["num"]), int(op["den"])
            old = int(m.gm_8[l, u])
            m.gm_8[l, u] = np.int8(np.clip((old * num + (den >> 1)) // den, 8, 127))
            edited += 1
            logs.append(f"  [{idx}] scale_gam[L{l}, u{u}]: {old} -> {int(m.gm_8[l, u])}")
        elif kind == "edit_wc_weight":
            assert m.head_bits == 4 and m.wc_per_layer == 1, "edit_wc_weight requires head_bits=4, wc_per_layer=1"
            bi, l, u = int(op["bidx"]), int(op["layer"]), int(op["unit"])
            sl = m.Wc_4[bi, l * rb_h : (l + 1) * rb_h]
            q = unpack_row_i4_raw_np(sl, H)
            old = int(q[u])
            new_v = int(np.clip(old + int(op["delta"]), -7, 7)) if "delta" in op else int(np.clip(int(op["value"]), -7, 7))
            q[u] = np.int8(new_v)
            m.Wc_4[bi, l * rb_h : (l + 1) * rb_h] = pack_row_i4_raw_np(q)
            edited += 1
            logs.append(f"  [{idx}] edit_wc[C{bi}, L{l}, u{u}]: {old:+d} -> {new_v:+d} (sc={int(m.Wcs[bi, l])})")
        elif kind == "edit_wf_weight":
            assert m.head_bits == 4 and m.wc_per_layer == 1, "edit_wf_weight requires head_bits=4, wc_per_layer=1"
            bi, kl, u = int(op["bidx"]), int(op.get("k_layer", 0)), int(op["unit"])
            sl = m.Wf_4[bi, kl * rb_h : (kl + 1) * rb_h]
            q = unpack_row_i4_raw_np(sl, H)
            old = int(q[u])
            new_v = int(np.clip(old + int(op["delta"]), -7, 7)) if "delta" in op else int(np.clip(int(op["value"]), -7, 7))
            q[u] = np.int8(new_v)
            m.Wf_4[bi, kl * rb_h : (kl + 1) * rb_h] = pack_row_i4_raw_np(q)
            edited += 1
            logs.append(f"  [{idx}] edit_wf[F{bi}, k{kl}, u{u}]: {old:+d} -> {new_v:+d} (sc={int(m.Wfs[bi, kl])})")
        elif kind == "scale_wcs_layer":
            assert m.head_bits == 4 and m.wc_per_layer == 1
            l, num, den = int(op["layer"]), int(op["num"]), int(op["den"])
            bidxs = [int(b) for b in op.get("bidxs", list(range(m.n_coarse)))]
            for bi in bidxs:
                old = int(m.Wcs[bi, l])
                m.Wcs[bi, l] = np.uint8(np.clip((old * num + (den >> 1)) // den, 1, 255))
                edited += 1
            logs.append(f"  [{idx}] scale_wcs_layer L{l} ({len(bidxs)} nodes) * {num}/{den}")
        elif kind == "auto_calibrate_biases":
            # Strictly fit ONLY on held-in train slice!
            assert tr_cal is not None and tr_cal_rst is not None and aux is not None and vocab is not None
            min_vis = int(op.get("min_visits", 80))
            max_d = int(op.get("max_delta", 12))
            s_num = int(op.get("shrink_num", 3))
            s_den = int(op.get("shrink_den", 4))
            cal_bytes = sum(len(vocab[int(t)].encode("utf-8")) for t in tr_cal.tolist())
            ev_c = m.eval_stream(
                tr_cal, tr_cal_rst, cal_bytes, aux,
                attn_win=attn_win, h2_win=h2_win, h3_win=h3_win, bench_standalone=False,
            )
            vi = ev_c["valid_idx"]
            lo = ev_c["lo"][vi].astype(np.float64) / 64.0
            tgts = tr_cal[vi].astype(np.int32)
            nn = m.n_nodes
            nd_cnt = np.zeros(nn, dtype=np.int64)
            nd_err = np.zeros(nn, dtype=np.float64)
            nd_var = np.zeros(nn, dtype=np.float64)
            pl_arr, pn_arr, pb_arr = m._path_len[tgts], m._path_nodes[tgts], m._path_bits[tgts]
            for d in range(m.MD):
                mk = d < pl_arr
                if not np.any(mk):
                    continue
                nds = pn_arr[mk, d]
                bits = pb_arr[mk, d].astype(np.float64)
                x = np.clip(lo[mk, d], -20.0, 20.0)
                p1 = 1.0 / (1.0 + np.exp(-x))
                np.add.at(nd_cnt, nds, 1)
                np.add.at(nd_err, nds, bits - p1)
                np.add.at(nd_var, nds, p1 * (1.0 - p1))
            n_ch = 0
            for nd in range(nn):
                if nd_cnt[nd] < min_vis or nd_var[nd] < 10.0:
                    continue
                di = int(round((nd_err[nd] / nd_var[nd]) * 64.0 * (s_num / float(s_den))))
                di = max(-max_d, min(max_d, di))
                if di == 0:
                    continue
                bi = int(m.node_bidx[nd])
                if int(m.node_is_fine[nd]):
                    m.bf_8[bi] = int(np.clip(int(m.bf_8[bi]) + di, -512, 512))
                else:
                    m.bc_8[bi] = int(np.clip(int(m.bc_8[bi]) + di, -512, 512))
                n_ch += 1
                edited += 1
            logs.append(f"  [{idx}] auto_calibrate_biases (train-only {len(tr_cal):,} toks): updated {n_ch}/{nn} node biases")
        elif kind == "calibrate_head_scales_and_biases":
            # Strictly fit ONLY on stratified held-in train windows across the full train stream!
            assert m.head_bits == 4 and m.wc_per_layer == 1, "calibrate_head_scales_and_biases requires head_bits=4, wc_per_layer=1"
            assert tr_mm is not None and aux is not None and vocab is not None
            n_win = int(op.get("n_windows", 32))
            win_len = int(op.get("win_len", 4096))
            fit_scales = bool(op.get("fit_scales", True))
            fit_coarse = bool(op.get("fit_coarse", True))
            fit_fine = bool(op.get("fit_fine", True))
            min_vis_c = int(op.get("min_visits_coarse", 120))
            min_vis_f = int(op.get("min_visits_fine", 300))
            prior_b = float(op.get("prior_b", 20.0))
            prior_s = float(op.get("prior_s", 120.0))
            max_db = int(op.get("max_db", 32))
            max_ds = int(op.get("max_ds", 80))
            max_scale = int(op.get("max_scale", 255))
            min_gain_bits = float(op.get("min_gain_bits", 1.0))
            # Optional Stage 2: held-in CV-guarded discrete int4 nibble GPTQ coordinate descent
            polish_nibbles = bool(op.get("polish_nibbles", False))
            polish_fine = bool(op.get("polish_fine", False))
            nibble_passes = int(op.get("nibble_passes", 2))
            nibble_max_dq = int(op.get("nibble_max_dq", 2))
            nibble_lam_q = float(op.get("nibble_lam_q", 2.0))
            nibble_min_vis = int(op.get("nibble_min_visits", 1500))
            nibble_min_coord_nats = float(op.get("nibble_min_coord_nats", 0.35))
            nibble_cv_min_bits = float(op.get("nibble_cv_min_bits", 0.50))

            t0 = time.perf_counter()
            ids_2d, rst_2d = sample_stratified_train_windows(tr_mm, nl_id, n_win, win_len)
            K, W = ids_2d.shape
            # Quick bit-exact parity check between batched tracer and single-stream C kernel
            pdiff0 = verify_tracer_parity(m, ids_2d[0, :64], rst_2d[0, :64], aux)
            assert pdiff0 == 0, f"Single-stream C parity failed: {pdiff0}"
            y_chk_s = trace_v34_backbone(m, ids_2d[0, :63], rst_2d[0, :63])["y"]
            y_tr_all = trace_v34_backbone_batch(m, ids_2d[:, :-1], rst_2d[:, :-1])  # [K, W-1, L, H] int8
            assert np.array_equal(y_tr_all[0, :63], y_chk_s), "Batched tracer parity mismatch!"
            dt_tr = time.perf_counter() - t0

            # Collect exact C logits (hm=full and hm=0) across all K windows
            t1 = time.perf_counter()
            tok_lens = np.array([len(s.encode("utf-8")) for s in vocab], dtype=np.int32)
            tot_bytes = int(np.sum(tok_lens[ids_2d]))
            pos_chunks: list[np.ndarray] = []
            nd_chunks: list[np.ndarray] = []
            bit_chunks: list[np.ndarray] = []
            lf_chunks: list[np.ndarray] = []
            lb_chunks: list[np.ndarray] = []
            for k in range(K):
                w_ids = ids_2d[k]
                w_rst = rst_2d[k]
                w_bytes = int(np.sum(tok_lens[w_ids]))
                ev_f = _eval_hm(m, w_ids, w_rst, w_bytes, aux, attn_win=attn_win, h2_win=h2_win, h3_win=h3_win, bench_standalone=False)
                ev_0 = _eval_hm(m, w_ids, w_rst, w_bytes, aux, attn_win=attn_win, h2_win=h2_win, h3_win=h3_win, bench_standalone=False, hm_override=0)
                vi = ev_f["valid_idx"]  # indices in 1..W-1
                tgts = w_ids[vi].astype(np.int32)
                pl_a = m._path_len[tgts]
                pn_a = m._path_nodes[tgts]
                pb_a = m._path_bits[tgts]
                lf_v = ev_f["lo"][vi]
                lb_v = ev_0["lo"][vi]
                base_pos = k * (W - 1) + (vi - 1)
                for d in range(m.MD):
                    mk = d < pl_a
                    if not np.any(mk):
                        continue
                    pos_chunks.append(base_pos[mk].astype(np.int32))
                    nd_chunks.append(pn_a[mk, d].astype(np.int32))
                    bit_chunks.append(pb_a[mk, d].astype(np.uint8))
                    lf_chunks.append(lf_v[mk, d].astype(np.int32))
                    lb_chunks.append(lb_v[mk, d].astype(np.int32))

            all_pos = np.concatenate(pos_chunks)
            all_nd = np.concatenate(nd_chunks)
            all_bit = np.concatenate(bit_chunks)
            all_lf = np.concatenate(lf_chunks)
            all_lb = np.concatenate(lb_chunks)
            order = np.argsort(all_nd, kind="mergesort")
            all_pos = all_pos[order]
            all_nd = all_nd[order]
            all_bit = all_bit[order]
            all_lf = all_lf[order]
            all_lb = all_lb[order]

            y_flat = y_tr_all.reshape(K * (W - 1), m.L, H)
            wc_r, wcs, wf_r, wfs = unpack_head_raw(m)
            nn = m.n_nodes
            starts = np.searchsorted(all_nd, np.arange(nn), side="left")
            ends = np.searchsorted(all_nd, np.arange(nn), side="right")

            tot_gain_bits = 0.0
            tot_nib_fit_bits = 0.0
            tot_nib_chk_bits = 0.0
            n_bc_ch = n_bf_ch = n_wcs_ch = n_wfs_ch = 0
            n_wcs_gt145 = n_wfs_gt145 = 0
            n_nib_nodes = n_nib_flips = 0
            top_gains: list[tuple[float, str]] = []
            max_c_err = 0

            for nd in range(nn):
                s_i, e_i = int(starts[nd]), int(ends[nd])
                cnt = e_i - s_i
                isf = int(m.node_is_fine[nd])
                if isf and (not fit_fine or cnt < min_vis_f):
                    continue
                if (not isf) and (not fit_coarse or cnt < min_vis_c):
                    continue
                bi = int(m.node_bidx[nd])
                pos = all_pos[s_i:e_i]
                y_f64 = all_bit[s_i:e_i].astype(np.float64)
                lf = all_lf[s_i:e_i]
                lb = all_lb[s_i:e_i]

                if isf:
                    l0_nd = m.fine_l0
                    M_ly = m.fine_layers
                    rsh = m.rsh_f
                    b0 = int(m.bf_8[bi])
                    s0 = wfs[bi].astype(np.int32).copy()
                    q0_nd = wf_r[bi]
                else:
                    l0_nd = 0
                    M_ly = m.L
                    rsh = m.rsh_c
                    b0 = int(m.bc_8[bi])
                    s0 = wcs[bi].astype(np.int32).copy()
                    q0_nd = wc_r[bi]

                D = np.empty((cnt, M_ly), dtype=np.int32)
                for cs in range(0, cnt, 32768):
                    ce = min(cnt, cs + 32768)
                    p_sl = pos[cs:ce]
                    with np.errstate(all="ignore"):
                        for k_ly in range(M_ly):
                            D[cs:ce, k_ly] = y_flat[p_sl, l0_nd + k_ly, :].astype(np.int32) @ q0_nd[k_ly].astype(np.int32)

                # Verify exact 0-LSB parity against C hm=0 logits on every visit
                base_0 = b0 + _shr_round_np((D * s0[None, :]).sum(axis=1), rsh + 3)
                c_err = int(np.max(np.abs(np.clip(base_0, -512, 512) - lb)))
                if c_err > max_c_err:
                    max_c_err = c_err
                assert c_err == 0, f"Exact C base-logit parity failed at node {nd}: max_diff={c_err}"

                hoff = np.where(np.abs(lf) < 512, lf - base_0, lf - lb)
                b_new, s_new, gain_bits = _solve_node_convex_newton(
                    D, b0, s0, hoff, y_f64, rsh,
                    fit_scales=fit_scales, prior_b=prior_b, prior_s=prior_s,
                    max_db=max_db, max_ds=max_ds, max_scale=max_scale,
                    min_gain_bits=min_gain_bits,
                )

                q_new = q0_nd
                n_fl = 0
                nib_chk = 0.0
                if polish_nibbles and cnt >= nibble_min_vis and ((not isf) or polish_fine):
                    q_cand, b_cand, s_cand, dg_fit, dg_chk, n_fl = _polish_node_nibbles_gptq(
                        y_flat, pos, l0_nd, M_ly, W - 1, q0_nd, D, b_new, s_new, hoff, y_f64, rsh,
                        fit_scales=fit_scales, prior_b=prior_b, prior_s=prior_s,
                        max_db=max_db, max_ds=max_ds, max_scale=max_scale,
                        n_passes=nibble_passes, max_dq=nibble_max_dq, lam_q=nibble_lam_q,
                        min_coord_nats=nibble_min_coord_nats, cv_min_bits=nibble_cv_min_bits,
                        min_gain_bits=min_gain_bits,
                    )
                    if n_fl > 0:
                        q_new = q_cand
                        b_new = b_cand
                        s_new = s_cand
                        gain_bits += dg_fit + dg_chk
                        tot_nib_fit_bits += dg_fit
                        tot_nib_chk_bits += dg_chk
                        nib_chk = dg_chk
                        n_nib_nodes += 1
                        n_nib_flips += n_fl

                if gain_bits <= 0.0 and n_fl == 0:
                    continue
                tot_gain_bits += gain_bits
                tag = f"{'F' if isf else 'C'}{bi:3d}(nd={nd:3d},cnt={cnt:5d})"
                if isf:
                    if b_new != b0:
                        m.bf_8[bi] = b_new
                        n_bf_ch += 1
                        edited += 1
                    for kl in range(M_ly):
                        if int(s_new[kl]) != int(s0[kl]):
                            m.Wfs[bi, kl] = np.uint8(s_new[kl])
                            n_wfs_ch += 1
                            edited += 1
                            if int(s_new[kl]) > 145:
                                n_wfs_gt145 += 1
                        if n_fl > 0 and not np.array_equal(q_new[kl], q0_nd[kl]):
                            pk = pack_row_i4_raw_np(q_new[kl])
                            assert np.array_equal(unpack_row_i4_raw_np(pk, H), q_new[kl]), "Wf int4 repack parity failed!"
                            m.Wf_4[bi, kl * rb_h : (kl + 1) * rb_h] = pk
                            edited += int(np.sum(q_new[kl] != q0_nd[kl]))
                else:
                    if b_new != b0:
                        m.bc_8[bi] = b_new
                        n_bc_ch += 1
                        edited += 1
                    for l in range(M_ly):
                        if int(s_new[l]) != int(s0[l]):
                            m.Wcs[bi, l] = np.uint8(s_new[l])
                            n_wcs_ch += 1
                            edited += 1
                            if int(s_new[l]) > 145:
                                n_wcs_gt145 += 1
                        if n_fl > 0 and not np.array_equal(q_new[l], q0_nd[l]):
                            pk = pack_row_i4_raw_np(q_new[l])
                            assert np.array_equal(unpack_row_i4_raw_np(pk, H), q_new[l]), "Wc int4 repack parity failed!"
                            m.Wc_4[bi, l * rb_h : (l + 1) * rb_h] = pk
                            edited += int(np.sum(q_new[l] != q0_nd[l]))
                sc_s = "/".join(str(int(v)) for v in s0) + "->" + "/".join(str(int(v)) for v in s_new)
                fl_s = f" | q_flips={n_fl:3d}(cv={nib_chk:+.1f}b)" if n_fl > 0 else ""
                top_gains.append((gain_bits, f"      {tag}: b {b0:+4d}->{b_new:+4d} | sc {sc_s}{fl_s} | save={gain_bits/tot_bytes:.5f} BPB"))

            dt_opt = time.perf_counter() - t1
            top_gains.sort(key=lambda r: r[0], reverse=True)
            wcs_meds = "/".join(f"{float(np.median(m.Wcs[:, l])):.0f}" for l in range(m.L))
            nib_s = (
                f" | GPTQ nibbles: {n_nib_flips} flips across {n_nib_nodes} nodes "
                f"(fit=-{tot_nib_fit_bits/(tot_bytes*0.75):.5f}, cv_chk=-{tot_nib_chk_bits/(tot_bytes*0.25):.5f} BPB)"
                if polish_nibbles else ""
            )
            logs.append(
                f"  [{idx}] calibrate_head_scales_and_biases ({K}x{W}={K*W:,} stratified train toks, trace={dt_tr:.1f}s opt={dt_opt:.1f}s, C_err={max_c_err}):\n"
                f"      train est gain=-{tot_gain_bits/tot_bytes:.5f} BPB | changed: bc={n_bc_ch} bf={n_bf_ch} "
                f"Wcs={n_wcs_ch} (>145:{n_wcs_gt145}) Wfs={n_wfs_ch} (>145:{n_wfs_gt145}) | Wcs_med(L0..3)={wcs_meds}{nib_s}"
            )
            for _, ln in top_gains[:12]:
                logs.append(ln)
        else:
            raise ValueError(f"Unknown WSP op: {kind}")
    return edited, logs


class _PrintTee:
    def write(self, msg: str) -> None:
        print(msg, flush=True)


def eval_snapshot(
    label: str,
    m: V34HybridModel,
    bpe: Any,
    aux: dict[str, Any],
    va_ids: np.ndarray,
    va_rst: np.ndarray,
    va_bytes: int,
    va100_ids: np.ndarray,
    va100_rst: np.ndarray,
    va100_bytes: int,
    args: argparse.Namespace,
    sig: np.ndarray,
    lsig: np.ndarray,
    elut: np.ndarray,
    show_prompts: bool = False,
) -> dict[str, Any]:
    ev_f = _eval_hm(
        m, va_ids, va_rst, va_bytes, aux,
        attn_win=args.attn_win, h2_win=args.h2_win, h3_win=args.h3_win, bench_standalone=True,
    )
    ev_100 = _eval_hm(
        m, va100_ids, va100_rst, va100_bytes, aux,
        attn_win=args.attn_win, h2_win=args.h2_win, h3_win=args.h3_win, bench_standalone=False,
    )
    ev_h3 = _eval_hm(
        m, va100_ids, va100_rst, va100_bytes, aux,
        attn_win=args.attn_win, h2_win=args.h2_win, h3_win=args.h3_win, bench_standalone=False, hm_override=8,
    )
    ev_noh = _eval_hm(
        m, va100_ids, va100_rst, va100_bytes, aux,
        attn_win=args.attn_win, h2_win=args.h2_win, h3_win=args.h3_win, bench_standalone=False, hm_override=0,
    )
    bpt = float(va_bytes) / float(max(1, len(va_ids) - 1))
    ppl = _bpb_to_ppl(float(ev_f["bpb_nat64"]), bpt)

    # Held-out Nx80 rollouts (n_heldout=15 matches tinystories_300k_bench.py; 50 gives tight variance)
    vocab = bpe.vocab
    is_glue = (aux["is_content"] == 0).astype(np.uint8)
    n_ho = max(1, int(args.n_heldout))
    hp = extract_heldout_prompts(va_ids, vocab, n_prompts=n_ho, prompt_len=32, start_lo=0)
    out_g, us_g = m.generate_batch(
        hp, aux, sig, lsig, elut,
        gen_len=80, top_k=1, beam_w=16, no_repeat_ngram=0,
        attn_win=args.attn_win, h2_win=args.h2_win, h3_win=args.h3_win, h3_scale=64,
        seed=5131, gen_head_mask=args.gen_head_mask,
    )
    ms_g = [score_rollout_metrics(p, row.tolist(), vocab, None, is_glue) for p, row in zip(hp, out_g)]
    res = {
        "label": label,
        "val_full": float(ev_f["bpb_nat64"]),
        "val_cal": float(ev_f["bpb_cal"]),
        "d07": float(ev_f["bpb_d07"]),
        "d8p": float(ev_f["bpb_d8p"]),
        "ppl": ppl,
        "t1": float(ev_f["t1"]),
        "val_100k": float(ev_100["bpb_nat64"]),
        "h3_100k": float(ev_h3["bpb_nat64"]),
        "noh_100k": float(ev_noh["bpb_nat64"]),
        "us_sa": float(ev_f["us_sa"]),
        "g_loop": 100.0 * sum(x["loop_4g_rate"] for x in ms_g) / len(ms_g),
        "g_zloop": 100.0 * sum(x["zero_4g_loop"] for x in ms_g) / len(ms_g),
        "g_qbal": 100.0 * sum(x["quote_bal"] for x in ms_g) / len(ms_g),
        "g_hasq": int(sum(x["has_quote"] for x in ms_g)),
        "g_n": len(ms_g),
        "g_topic": 100.0 * sum(x["topic_ret_tok"] for x in ms_g) / len(ms_g),
        "g_sent": 100.0 * sum(x["sent_end"] for x in ms_g) / len(ms_g),
        "g_us": float(us_g),
    }
    print(
        f"  [{label:10s}] Val-Full={res['val_full']:.4f} (d07={res['d07']:.4f}+d8p={res['d8p']:.4f}, PPL={res['ppl']:.2f}, T1={res['t1']:.2f}%) | "
        f"100K={res['val_100k']:.4f} (H3={res['h3_100k']:.4f}, noH={res['noh_100k']:.4f}) | {res['us_sa']:.2f} us/tok"
    )
    print(
        f"               {len(hp):2d}x80 Greedy (hm={args.gen_head_mask}): 4g-Loop={res['g_loop']:5.1f}% (ZeroLoop={res['g_zloop']:5.1f}%) | "
        f"QuoteBal={res['g_qbal']:5.1f}% (hasQ={res['g_hasq']}/{res['g_n']}) | TopicRet={res['g_topic']:5.1f}% | SentEnd={res['g_sent']:5.1f}% | {res['g_us']:.1f} us/tok"
    )
    if show_prompts:
        run_rollouts(
            m, "v34", label, bpe, aux, va_ids, sig, lsig, elut,
            args.attn_win, args.h2_win, args.h3_win,
            gen_len=80, n_heldout=0, lowercase=False, prompts_override=list(DEFAULT_STORY_PROMPTS),
            tee=_PrintTee(), gen_head_mask=args.gen_head_mask,
        )
    return res


def cmd_eval(args: argparse.Namespace) -> None:
    ckpt_p = Path(args.ckpt)
    backend, bpe, tree, aux, m, meta = load_cp1_bundle(ckpt_p)
    assert backend == "v34", f"Expected v34 checkpoint, got {backend}"
    assert isinstance(m, V34HybridModel)
    V = len(bpe.vocab)
    case_tag = str(meta.get("case", "mixed"))
    nl_id = int(aux["nl_id"])
    _, va_ids, va_bytes, cname = load_cached_streams(Path(args.cache_dir), bpe.vocab, V, case_tag, args.val_bytes)
    assert va_ids is not None, f"Could not find matching cached val slice in {args.cache_dir}"
    va_rst = _make_reset_mask(va_ids, nl_id, True)
    va100_ids, va100_bytes = _prefix_for_bytes(va_ids, bpe, 100_000)
    va100_rst = _make_reset_mask(va100_ids, nl_id, True)
    sig, lsig, elut = build_sigmoid_lut_q16(), build_log_sig_lut_q9(), build_exp_lut_q16()
    bpe_b = bpe_serialized_bytes(bpe)
    acct = format_v34_accounting(m, V, tree, bpe_b, args.attn_win, args.h3_win)
    print("=" * 96)
    print(f"[WSP EVAL] {ckpt_p.name} ({acct['strict_total_bytes']/1024:.2f} KiB strict) | Val={cname} ({va_bytes:,} B)")
    print("=" * 96)
    eval_snapshot("EVAL", m, bpe, aux, va_ids, va_rst, va_bytes, va100_ids, va100_rst, va100_bytes, args, sig, lsig, elut, show_prompts=args.show_prompts)


def cmd_edit(args: argparse.Namespace) -> None:
    ckpt_p = Path(args.ckpt)
    backend, bpe, tree, aux, m, meta = load_cp1_bundle(ckpt_p)
    assert backend == "v34", f"Expected v34 checkpoint, got {backend}"
    assert isinstance(m, V34HybridModel)
    V = len(bpe.vocab)
    case_tag = str(meta.get("case", "mixed"))
    nl_id = int(aux["nl_id"])
    tr_mm, va_ids, va_bytes, cname = load_cached_streams(Path(args.cache_dir), bpe.vocab, V, case_tag, args.val_bytes)
    assert va_ids is not None, f"Could not find matching cached val slice in {args.cache_dir}"
    va_rst = _make_reset_mask(va_ids, nl_id, True)
    va100_ids, va100_bytes = _prefix_for_bytes(va_ids, bpe, 100_000)
    va100_rst = _make_reset_mask(va100_ids, nl_id, True)
    sig, lsig, elut = build_sigmoid_lut_q16(), build_log_sig_lut_q9(), build_exp_lut_q16()

    patch_doc = json.loads(Path(args.patch_json).read_text(encoding="utf-8"))
    ops = patch_doc["ops"] if isinstance(patch_doc, dict) else patch_doc
    pname = patch_doc.get("name", Path(args.patch_json).stem) if isinstance(patch_doc, dict) else Path(args.patch_json).stem

    print("=" * 96)
    print(f"[WSP EDIT] Patch={pname} | Target={ckpt_p.name} | Val={cname} ({va_bytes:,} B)")
    print("=" * 96)
    r_base = eval_snapshot("BASE", m, bpe, aux, va_ids, va_rst, va_bytes, va100_ids, va100_rst, va100_bytes, args, sig, lsig, elut, show_prompts=False)

    tr_cal = tr_cal_rst = None
    if tr_mm is not None:
        cal_n = min(int(args.cal_toks), len(tr_mm) - int(args.diag_offset) - 1)
        tr_cal = np.ascontiguousarray(tr_mm[args.diag_offset : args.diag_offset + cal_n], dtype=np.uint16)
        tr_cal_rst = _make_reset_mask(tr_cal, nl_id, True)

    n_ed, logs = apply_wsp_patch(
        m, ops, tr_cal=tr_cal, tr_cal_rst=tr_cal_rst, aux=aux, vocab=bpe.vocab,
        attn_win=args.attn_win, h2_win=args.h2_win, h3_win=args.h3_win,
        tr_mm=tr_mm, nl_id=nl_id,
    )
    pct = 100.0 * n_ed / float(max(1, m.param_count()))
    print(f"\nApplied {len(ops)} WSP op(s) | Modified {n_ed:,} / {m.param_count():,} params ({pct:.4f}%):")
    for ln in logs:
        print(ln)

    print("\n--- Held-Out Official Val Evaluation (BEFORE vs AFTER) ---")
    r_edit = eval_snapshot("WSP_EDIT", m, bpe, aux, va_ids, va_rst, va_bytes, va100_ids, va100_rst, va100_bytes, args, sig, lsig, elut, show_prompts=args.show_prompts)
    print(
        f"\n  [DELTA] Val-Full: {r_edit['val_full']-r_base['val_full']:+.4f} BPB | "
        f"Val-100K: {r_edit['val_100k']-r_base['val_100k']:+.4f} (noH: {r_edit['noh_100k']-r_base['noh_100k']:+.4f}) | "
        f"Greedy 4g-Loop: {r_edit['g_loop']-r_base['g_loop']:+.1f}% | QuoteBal: {r_edit['g_qbal']-r_base['g_qbal']:+.1f}%"
    )

    if args.out_ckpt:
        out_p = Path(args.out_ckpt)
        bpe_b = bpe_serialized_bytes(bpe)
        acct = format_v34_accounting(m, V, tree, bpe_b, args.attn_win, args.h3_win)
        meta_new = dict(meta)
        meta_new["wsp_patch"] = pname
        meta_new["wsp_params_edited"] = int(n_ed)
        meta_new["val_bpb"] = round(r_edit["val_full"], 4)
        meta_new["val_t1"] = round(r_edit["t1"], 2)
        save_cp1_bundle(out_p, "v34", bpe, tree, aux, m.to_payload(), meta_new)
        _, _, _, _, m_rt, _ = load_cp1_bundle(out_p)
        ev_rt = m_rt.eval_stream(va100_ids, va100_rst, va100_bytes, aux, attn_win=args.attn_win, h2_win=args.h2_win, h3_win=args.h3_win, bench_standalone=False)
        assert abs(float(ev_rt["bpb_nat64"]) - r_edit["val_100k"]) < 1e-9, "Reload parity failed after WSP edit!"
        print(f"  [Saved] {out_p} ({acct['strict_total_bytes']/1024:.2f} KiB strict, reload_parity=OK)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Weight-Space Programming (WSP) X-Ray & Patcher for v34++ models.")
    ap.add_argument("--mode", choices=["read", "edit", "eval"], required=True)
    ap.add_argument("--ckpt", type=str, required=True, help="Path to saved v34 inference .npz bundle")
    ap.add_argument("--patch-json", type=str, default="", help="Path to JSON patch file (for --mode edit)")
    ap.add_argument("--out-ckpt", type=str, default="", help="Optional output path to save edited .npz bundle")
    ap.add_argument("--cache-dir", type=str, default="/tmp/ts300k_cache")
    ap.add_argument("--val-bytes", type=int, default=200_000)
    ap.add_argument("--diag-offset", type=int, default=1_000_000, help="Token offset into cached train stream for held-in diagnostics")
    ap.add_argument("--diag-toks", type=int, default=4096, help="Train tokens for exact neuron activation & quote census")
    ap.add_argument("--cal-toks", type=int, default=16384, help="Train tokens for SemFreq node residual & bias X-Ray")
    ap.add_argument("--attn-win", type=int, default=1024)
    ap.add_argument("--h2-win", type=int, default=128)
    ap.add_argument("--h3-win", type=int, default=1024)
    ap.add_argument("--n-heldout", type=int, default=15, help="Held-out val prompts for greedy rollout audit (default: 15)")
    ap.add_argument("--gen-head-mask", type=int, default=8, help="Head mask for greedy rollout evaluation (default: 8 = H3-only)")
    ap.add_argument("--show-prompts", action="store_true", help="Print the 6 standard story prompt completions after edit/eval")
    args = ap.parse_args()
    if args.mode == "read":
        cmd_read(args)
    elif args.mode == "eval":
        cmd_eval(args)
    else:
        if not args.patch_json:
            raise ValueError("--patch-json is required for --mode edit")
        cmd_edit(args)


if __name__ == "__main__":
    main()
