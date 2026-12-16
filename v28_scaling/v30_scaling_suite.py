#!/usr/bin/env python3
"""
v30_scaling_suite.py

Pure-Integer, Zero-Float, Zero-BPTT Hardware-__dp4a Scaling Suite for `v30`
(Deep Local-Loss Compositional Tsetlin + Multi-Head Bipolar-Delta Fast-Weight Memory).

100% reuses cached `./v28_data/` (FineWeb-Edu WordBoundaryBPE-8192 `50m / 250m / 1g`,
`Val-100KB`, `Val-500KB`) and writes directly into `./v28_results/` so
`v28_scaling_law_suite.py --mode report` automatically plots `v30`'s scaling slope `alpha`
side-by-side against `transformer_bf16`, `deltanet_bf16`, `v28`, and `v29.1`.

Modes:
  1. `--mode verify_v30`
       4-way BIT-EXACT CPU<->GPU parity (`max_abs_diff == 0`) across ALL 48 weight/M/V
       tensors + multi-segment streaming eval across all 3 `local_mode`s & all `delta_mode`s,
       plus real `__dp4a` GPU throughput benchmark at 16 MB and 64 MB.
  2. `--mode gate_50m`
       Fast `50m` (`13.06M` toks) `<= 16.00 MB` equal-byte ablation gate:
         - Check 1 (Width vs. Local-Loss Depth): `v30A_1L_wide` vs `v30B_2L_joint` vs
           `v30B_4L_joint` vs `v30B_4L_greed` vs `v30B_4L_casc` (all 100% compositional, ~15.5 MB).
         - Check 2 (Isolated Bipolar-Delta Memory): `0H (0KB)` vs `4H (8KB)` vs `8H (16KB)`
           vs `16H (32KB)` across `Hard-Delta / Hebbian / Hybrid-Delta` on Check-1 winner.
         - Check 3 (100% Compositional vs. 90%/10% Lean Top-Freq Lexical Anchor):
           `100% v30` vs `~13.8 MB v30 + ~2.0 MB` top-frequency bigram/trigram anchor.
       Saves per-run JSONs (auto-resume!) + winning recipe in `out_dir/v30_gate_50m/winner.json`.
  3. `--mode sweep_scaling`
       Runs winning `v30` architecture (auto-loaded from `winner.json`, or explicit `--preset`)
       at BOTH `16 MB` and `64 MB` across `50m -> 250m -> 1g` with smooth shard-level integer
       step annealing, writing `tsetlin_v30_{scale}_{budget}mb.json` into `--out-dir`
       (with auto-resume!) and printing the empirical power-law slope `alpha`.
"""

import argparse
import copy
import ctypes
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

SUITE_DIR = Path(__file__).resolve().parent
REPO_ROOT = SUITE_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SUITE_DIR) not in sys.path:
    sys.path.insert(0, str(SUITE_DIR))

from tsetlin_lm_v15_factorized import EXP_LUT_NP
from tsetlin_lm_v27_stage2_steering import build_mh_lex_bloom_table
from tsetlin_lm_v30_deep import (
    V30DeepCompositionalModule,
    build_v30_delta_mem_codes,
    eval_bpb_from_logits,
    load_v30_kernel,
)

V30_CU_SRC = SUITE_DIR / "v30_cuda_trainer.cu"
V30_CU_SO = SUITE_DIR / "libv30_cuda.so"


def _cptr(arr: np.ndarray | None, ctype=ctypes.c_void_p):
    if arr is None:
        return None
    if ctype is ctypes.c_void_p:
        return ctypes.c_void_p(arr.ctypes.data)
    return arr.ctypes.data_as(ctypes.POINTER(ctype))


def ensure_v30_cuda_so(arch: str = "native") -> ctypes.CDLL:
    deps = [V30_CU_SRC, SUITE_DIR / "v28_integer_math.h", SUITE_DIR / "v30_delta_mem.h"]
    need = (not V30_CU_SO.exists()) or any(d.stat().st_mtime > V30_CU_SO.stat().st_mtime for d in deps)
    if need:
        cmd = [
            "nvcc", "-O3", f"-arch={arch}", "-Xcompiler", "-fPIC", "-shared",
            f"-I{SUITE_DIR}", "-o", str(V30_CU_SO), str(V30_CU_SRC),
        ]
        try:
            subprocess.run(cmd, check=True)
        except subprocess.CalledProcessError:
            if arch != "native":
                raise
            print("  [v30_cuda] -arch=native unsupported by this nvcc; falling back to -arch=compute_89 PTX JIT...", flush=True)
            cmd_fb = [
                "nvcc", "-O3", "-arch=compute_89", "-Xcompiler", "-fPIC", "-shared",
                f"-I{SUITE_DIR}", "-o", str(V30_CU_SO), str(V30_CU_SRC),
            ]
            subprocess.run(cmd_fb, check=True)

    lib = ctypes.CDLL(str(V30_CU_SO))
    vp = ctypes.c_void_p
    c_i32 = ctypes.c_int32

    lib.v30_cuda_train_deep_epoch.argtypes = [
        # N_tok, n_chunks, 15 input pointers
        c_i32, c_i32, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp,
        # 12 shape/mode ints
        c_i32, c_i32, c_i32, c_i32, c_i32, c_i32, c_i32, c_i32, c_i32, c_i32, c_i32, c_i32,
        # 18 shift/hyperparam ints
        c_i32, c_i32, c_i32, c_i32, c_i32, c_i32, c_i32, c_i32, c_i32,
        c_i32, c_i32, c_i32, c_i32, c_i32, c_i32, c_i32, c_i32, c_i32,
        # exp_lut, lut_len
        vp, c_i32,
        # 16 weights + 16 M + 16 V = 48 pointers
        *([vp] * 48),
        # v31 ternary-latch controls + T_thr + stats_out
        c_i32, c_i32, c_i32, c_i32, vp, vp,
        # v32 DFA controls + fixed random B_cls [L, H, 256]
        c_i32, c_i32, vp,
    ]
    lib.v30_cuda_train_deep_epoch.restype = c_i32

    lib.v30_cuda_eval_int8_stream.argtypes = [
        # N + 11 input pointers
        c_i32, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp,
        # 11 shape/mode ints + 8 shift ints
        *([c_i32] * 19),
        # 16 quantized weight/bias pointers + 2 outputs
        *([vp] * 18),
        # v31 ternary-latch controls + T_thr
        c_i32, c_i32, vp,
    ]
    lib.v30_cuda_eval_int8_stream.restype = c_i32
    return lib


def train_v30_epoch_gpu(
    lib_cu: ctypes.CDLL,
    mod: V30DeepCompositionalModule,
    chunk_off: np.ndarray,
    chunk_order: np.ndarray,
    ids: np.ndarray,
    tok_to_cls: np.ndarray,
    tok_to_loc: np.ndarray,
    cls_off: np.ndarray,
    wrd_off: np.ndarray | None,
    base_cls: np.ndarray | None,
    base_wrd: np.ndarray | None,
    feat_table: np.ndarray,
    exp_lut: np.ndarray,
    mem_codes=None,
    local_mode: int = 2,
    active_layer: int = 0,
    batch_chunks: int = 128,
    step_cls: int = 24,
    step_wrd: int = 24,
    step_w: int = 20,
    step_g: int = 12,
    step_tok: int = 20,
    step_mem: int = 18,
    wd_shift: int = 10,
    wd_shift_wrd: int = 9,
    collect_stats: bool = True,
) -> dict[str, Any]:
    tk_k = ck_k = tv_u = cv_u = wv_u = None
    if mem_codes is not None:
        tk_k, ck_k, tv_u, cv_u, wv_u = mem_codes
    w_ptrs = [_cptr(getattr(mod, k)) for k in mod._weight_names]
    m_ptrs = [_cptr(mod.M[k]) for k in mod._weight_names]
    v_ptrs = [_cptr(mod.V[k]) for k in mod._weight_names]
    stats_arr = np.zeros(4, dtype=np.uint64) if collect_stats else None
    rc = lib_cu.v30_cuda_train_deep_epoch(
        len(ids), len(chunk_order),
        _cptr(chunk_off), _cptr(chunk_order), _cptr(ids),
        _cptr(tok_to_cls), _cptr(tok_to_loc), _cptr(cls_off), _cptr(wrd_off),
        _cptr(base_cls), _cptr(base_wrd), _cptr(feat_table),
        _cptr(tk_k), _cptr(ck_k), _cptr(tv_u), _cptr(cv_u), _cptr(wv_u),
        mod.K_in, mod.N_in, mod.V_cls, mod.V_wrd,
        mod.n_layers, mod.H, mod.H_s2, mod.use_tok_emb,
        mod.n_mem_heads, mod.delta_overwrite, int(local_mode), int(active_layer),
        mod.in_u_sh, mod.in_g_rsh, mod.rec_u_rsh, mod.rec_g_rsh,
        mod.up_u_rsh, mod.up_g_rsh, mod.out_cls_rsh, mod.out_wrd_rsh, mod.s2_cred_rsh,
        int(batch_chunks), int(step_cls), int(step_wrd), int(step_w), int(step_g),
        int(step_tok), int(step_mem), int(wd_shift), int(wd_shift_wrd),
        _cptr(exp_lut), len(exp_lut),
        *w_ptrs, *m_ptrs, *v_ptrs,
        mod.ternary_mode, mod.density_shift, mod.t_min, mod.t_max,
        _cptr(mod.T_thr), _cptr(stats_arr),
        mod.dfa_mode, mod.dfa_rsh, _cptr(mod.B_cls),
    )
    if rc != 0:
        raise RuntimeError(f"v30_cuda_train_deep_epoch failed with rc={rc}")
    if stats_arr is None:
        return {}
    fires = int(stats_arr[0])
    steps = int(stats_arr[1])
    dead = int(stats_arr[2])
    sum_t = int(stats_arr[3])
    end_layer = int(active_layer) if int(local_mode) == 0 else (mod.n_layers - 1)
    tot_act_lat = (end_layer + 1) * mod.H
    return {
        "total_fires": fires,
        "latch_steps": steps,
        "density_pct": (100.0 * fires / steps) if steps > 0 else 0.0,
        "dead_latches": dead,
        "total_latches": tot_act_lat,
        "sum_T": sum_t,
        "mean_T": float(sum_t) / max(1, mod.n_layers * mod.H),
    }


def eval_v30_stream_gpu(
    lib_cu: ctypes.CDLL,
    mod: V30DeepCompositionalModule,
    ids: np.ndarray,
    feat_table: np.ndarray,
    tok_to_cls: np.ndarray,
    cls_off: np.ndarray,
    wrd_off: np.ndarray,
    reset_flags: np.ndarray | None = None,
    mem_codes=None,
    eval_layers: int | None = None,
):
    N = len(ids)
    q = mod.export_quantized_int8()
    out_cls = np.empty((N, mod.V_cls), dtype=np.int32)
    out_wrd = np.empty(int(wrd_off[-1]), dtype=np.int32)
    tk_k = ck_k = tv_u = cv_u = wv_u = None
    if mem_codes is not None:
        tk_k, ck_k, tv_u, cv_u, wv_u = mem_codes
    el = mod.n_layers if eval_layers is None else int(eval_layers)

    t0 = time.perf_counter()
    rc = lib_cu.v30_cuda_eval_int8_stream(
        N, _cptr(ids), _cptr(reset_flags), _cptr(feat_table),
        _cptr(tk_k), _cptr(ck_k), _cptr(tv_u), _cptr(cv_u), _cptr(wv_u),
        _cptr(tok_to_cls), _cptr(cls_off), _cptr(wrd_off),
        mod.K_in, mod.N_in, mod.V_cls, mod.V_wrd,
        mod.n_layers, el, mod.H, mod.H_s2, mod.use_tok_emb,
        mod.n_mem_heads, mod.delta_overwrite,
        mod.in_u_sh, mod.in_g_rsh, mod.rec_u_rsh, mod.rec_g_rsh,
        mod.up_u_rsh, mod.up_g_rsh, mod.out_cls_rsh, mod.out_wrd_rsh,
        _cptr(q["Wuin8"]), _cptr(q["Wgin8"]), _cptr(q["Wtoku8"]), _cptr(q["Wtokg8"]),
        _cptr(q["Wup8"]), _cptr(q["Wgup8"]), _cptr(q["Wurec8"]), _cptr(q["Wgrec8"]),
        _cptr(q["bu_e"]), _cptr(q["bg_e"]), _cptr(q["Wocls8"]), _cptr(q["Wowrd8"]),
        _cptr(q["bc_e"]), _cptr(q["bw_e"]), _cptr(q["Wmc8"]), _cptr(q["Wmw8"]),
        _cptr(out_cls), _cptr(out_wrd),
        mod.ternary_mode, mod.density_shift, _cptr(mod.T_thr),
    )
    dt = time.perf_counter() - t0
    if rc != 0:
        raise RuntimeError(f"v30_cuda_eval_int8_stream failed with rc={rc}")
    us_tok = dt * 1e6 / max(1, N - 1)
    return out_cls, out_wrd, us_tok


# =============================================================================
# 1. MODE: verify_v30 (4-WAY BIT-EXACT CPU<->GPU PARITY + __dp4a THROUGHPUT)
# =============================================================================

def run_verify_v30(arch: str = "native") -> None:
    print("=" * 78)
    print("[v30] MODE: verify_v30 (4-Way Bit-Exact CPU<->GPU Parity + __dp4a Throughput)")
    print("=" * 78)
    if torch.cuda.is_available():
        cc = torch.cuda.get_device_capability(0)
        props = torch.cuda.get_device_properties(0)
        print(f"  CUDA Device: sm_{cc[0]}{cc[1]} | {props.multi_processor_count} SMs | {props.total_memory / (1024**3):.2f} GiB VRAM")

    lib_cpu = load_v30_kernel()
    lib_cu = ensure_v30_cuda_so(arch=arch)

    rng = np.random.default_rng(3030)
    V = 512
    # Build synthetic balanced 256-class hierarchy (24 singletons + 232 multi-classes of size 1..4)
    tok_to_cls = np.zeros(V, dtype=np.uint8)
    tok_to_loc = np.zeros(V, dtype=np.uint8)
    cls_sizes = np.zeros(256, dtype=np.uint16)
    for c in range(256):
        cls_sizes[c] = 1 if c < 24 else 2
    cls_sizes[255] = V - int(cls_sizes[:255].sum())
    cls_off = np.zeros(257, dtype=np.uint16)
    cls_off[1:] = np.cumsum(cls_sizes)
    cls_members = np.arange(V, dtype=np.uint16)
    for c in range(256):
        o0, o1 = int(cls_off[c]), int(cls_off[c + 1])
        for m, tok in enumerate(range(o0, o1)):
            tok_to_cls[tok] = c
            tok_to_loc[tok] = m

    feat_table = np.ascontiguousarray(rng.integers(0, 512, size=(V, 10), dtype=np.uint16))
    mem_codes = build_v30_delta_mem_codes(V, tok_to_cls, cls_members, seed=3031)
    exp_lut = np.ascontiguousarray(EXP_LUT_NP, dtype=np.int32)

    N_tok = 4096
    ids = np.ascontiguousarray(rng.integers(0, V, size=N_tok, dtype=np.uint16))
    chunk_off = np.arange(0, N_tok + 1, 128, dtype=np.int32)
    nc = len(chunk_off) - 1
    chunk_order = np.ascontiguousarray(rng.permutation(nc), dtype=np.int32)
    w_lens = cls_sizes[tok_to_cls[ids]].astype(np.uint64)
    w_off = np.zeros(N_tok + 1, dtype=np.uint64)
    w_off[1:] = np.cumsum(w_lens)
    base_cls = np.ascontiguousarray(rng.integers(-200, 201, size=(N_tok, 256), dtype=np.int16))
    base_wrd = np.ascontiguousarray(rng.integers(-200, 201, size=int(w_off[-1]), dtype=np.int16))

    # One-time CUDA context + PTX JIT warm-up so reported GPU timings reflect steady-state execution
    _mw = V30DeepCompositionalModule(lib_cpu, N_in=512, K_in=10, V_cls=256, V_wrd=V, n_layers=1, H=256, H_s2=64, use_tok_emb=1, n_mem_heads=4, delta_overwrite=2, seed=3000)
    eval_v30_stream_gpu(lib_cu, _mw, ids[:16], feat_table, tok_to_cls, cls_off, w_off[:17], mem_codes=mem_codes)

    def _check_train_parity(tag, L, H, Hs2, n_mem, dmode, lmode, al, use_base):
        m_cpu = V30DeepCompositionalModule(
            lib_cpu, N_in=512, K_in=10, V_cls=256, V_wrd=V,
            n_layers=L, H=H, H_s2=Hs2, use_tok_emb=1,
            n_mem_heads=n_mem, delta_overwrite=dmode, seed=3050 + lmode,
        )
        m_gpu = V30DeepCompositionalModule(
            lib_cpu, N_in=512, K_in=10, V_cls=256, V_wrd=V,
            n_layers=L, H=H, H_s2=Hs2, use_tok_emb=1,
            n_mem_heads=n_mem, delta_overwrite=dmode, seed=3050 + lmode,
        )
        bc = base_cls if use_base else None
        bw = base_wrd if use_base else None
        wo = w_off if use_base else None

        t0 = time.perf_counter()
        m_cpu.train_epoch_cpu(
            chunk_off, chunk_order, ids, tok_to_cls, tok_to_loc, cls_off, wo, bc, bw,
            feat_table, exp_lut, mem_codes=mem_codes, local_mode=lmode, active_layer=al,
            batch_chunks=8, step_cls=20, step_wrd=20, step_w=16, step_g=12, step_tok=20, step_mem=16,
        )
        t_cpu = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        train_v30_epoch_gpu(
            lib_cu, m_gpu, chunk_off, chunk_order, ids, tok_to_cls, tok_to_loc, cls_off, wo, bc, bw,
            feat_table, exp_lut, mem_codes=mem_codes, local_mode=lmode, active_layer=al,
            batch_chunks=8, step_cls=20, step_wrd=20, step_w=16, step_g=12, step_tok=20, step_mem=16,
        )
        t_gpu = (time.perf_counter() - t1) * 1000.0

        diffs = []
        for k in m_cpu._weight_names:
            for grp, ac, ag in [
                (k, getattr(m_cpu, k), getattr(m_gpu, k)),
                (f"M.{k}", m_cpu.M[k], m_gpu.M[k]),
                (f"V.{k}", m_cpu.V[k], m_gpu.V[k]),
            ]:
                d = int(np.max(np.abs(ac.astype(np.int64) - ag.astype(np.int64))))
                if d > 0:
                    diffs.append((d, grp))
        diffs.sort(reverse=True)
        max_diff = diffs[0][0] if diffs else 0
        worst = diffs[0][1] if diffs else ""
        print(f"  {tag}: max_abs_diff = {max_diff} (all 48 tensors) | CPU={t_cpu:.1f}ms vs GPU={t_gpu:.1f}ms [{'PASS' if max_diff == 0 else 'FAIL'}]", flush=True)
        if diffs:
            print(f"    Top mismatches ({len(diffs)}/48): {diffs[:8]}", flush=True)
        assert max_diff == 0, f"{tag} MISMATCH on {worst}: max_abs_diff={max_diff}"
        return m_gpu

    m_eval = _check_train_parity("[1/4] Train simul_joint (L=3, H=256, Hs2=128, 16H Hybrid-D, +base)", 3, 256, 128, 16, 2, 2, 0, True)
    _check_train_parity("[2/4] Train simul_casc  (L=2, H=512, Hs2=128, 8H  Hard-D,  solo)", 2, 512, 128, 8, 1, 1, 0, False)
    _check_train_parity("[3/4] Train greedy_frz  (L=2, H=256, Hs2=64,  16H Hebbian, al=1)", 2, 256, 64, 16, 0, 0, 1, False)

    # [4/4] Multi-segment streaming eval parity + real 16 MB / 64 MB __dp4a throughput benchmark
    reset_flags = np.zeros(N_tok, dtype=np.uint8)
    reset_flags[512] = 1
    reset_flags[1777] = 1
    reset_flags[1778] = 1  # edge case: consecutive resets!
    reset_flags[3000] = 1
    oc_c, ow_c, _ = m_eval.eval_stream_int8_cpu(ids, feat_table, tok_to_cls, cls_off, w_off, reset_flags=reset_flags, mem_codes=mem_codes)
    oc_g, ow_g, _ = eval_v30_stream_gpu(lib_cu, m_eval, ids, feat_table, tok_to_cls, cls_off, w_off, reset_flags=reset_flags, mem_codes=mem_codes)
    cd = int(np.max(np.abs(oc_c.astype(np.int64) - oc_g.astype(np.int64))))
    wd = int(np.max(np.abs(ow_c.astype(np.int64) - ow_g.astype(np.int64))))
    print(f"  [4/4] Eval Stream (multi-seg resets): cls_diff={cd}, wrd_diff={wd} [{'PASS' if (cd == 0 and wd == 0) else 'FAIL'}]", flush=True)
    assert cd == 0 and wd == 0, f"Eval stream mismatch: cls={cd}, wrd={wd}"
    print("  [ALL PASS] v30 __dp4a CUDA trainer & evaluator are 100.000% BIT-EXACT with C99 CPU!\n")

    # Quick real-scale __dp4a GPU throughput check at V=8192 (16 MB & 64 MB!)
    print("  [Throughput Bench] Measuring real __dp4a GPU speed at V=8,192 (131,072 toks = 512x256 chunks):")
    Vb = 8192
    t2c_b = np.arange(Vb, dtype=np.uint8)
    t2l_b = np.zeros(Vb, dtype=np.uint8)
    cs_b = np.full(256, 32, dtype=np.uint16)
    co_b = np.zeros(257, dtype=np.uint16)
    co_b[1:] = np.cumsum(cs_b)
    for c in range(256):
        t2c_b[c * 32 : (c + 1) * 32] = c
        t2l_b[c * 32 : (c + 1) * 32] = np.arange(32, dtype=np.uint8)
    ft_b = np.ascontiguousarray(rng.integers(0, 512, size=(Vb, 10), dtype=np.uint16))
    mc_b = build_v30_delta_mem_codes(Vb, t2c_b, np.arange(Vb, dtype=np.uint16), seed=3099)
    Nb = 131_072
    ids_b = np.ascontiguousarray(rng.integers(0, Vb, size=Nb, dtype=np.uint16))
    ch_b = np.arange(0, Nb + 1, 256, dtype=np.int32)
    ord_b = np.arange(len(ch_b) - 1, dtype=np.int32)

    for lbl, L, H, Hs2 in [
        ("16MB-4L-Joint (L=4, H=512,  Hs2=304)", 4, 512, 304),
        ("16MB-1L-Wide  (L=1, H=1024, Hs2=704)", 1, 1024, 704),
        ("64MB-4L-Joint (L=4, H=1536, Hs2=1280)", 4, 1536, 1280),
        ("64MB-2L-Joint (L=2, H=2048, Hs2=1664)", 2, 2048, 1664),
    ]:
        mb_mod = V30DeepCompositionalModule(lib_cpu, 512, 10, 256, Vb, L, H, Hs2, 1, 16, 2, seed=3070)
        t0 = time.perf_counter()
        train_v30_epoch_gpu(
            lib_cu, mb_mod, ch_b, ord_b, ids_b, t2c_b, t2l_b, co_b, None, None, None,
            ft_b, exp_lut, mem_codes=mc_b, local_mode=2, batch_chunks=128,
        )
        dt = time.perf_counter() - t0
        tps = Nb / max(1e-6, dt)
        ep_50m = 13_061_180 / tps
        ep_1g_m = (254_155_735 / tps) / 60.0
        fmb = mb_mod.footprint_bytes() / (1024.0 * 1024.0)
        print(f"    {lbl:38s} | {fmb:5.2f} MB | {tps/1e3:7.1f}k tok/s | 50m={ep_50m:4.1f}s/ep | 1g={ep_1g_m:4.1f} min/ep", flush=True)


# =============================================================================
# 2. SHARED FINEWEB-EDU DATA & LEAN 10% ANCHOR HELPERS
# =============================================================================

def load_v28_cached_env(data_dir: Path) -> dict[str, Any]:
    d_bpe = torch.load(data_dir / "bpe8192_vocab.pt", weights_only=False)
    vocab = d_bpe["vocab"]
    V = len(vocab)
    nl_id = next((i for i, tok in enumerate(vocab) if tok == "\n"), 0)
    val_100k = np.ascontiguousarray(d_bpe["val_100k_ids"], dtype=np.uint16)
    val_100k_bytes = int(d_bpe["val_100k_bytes"])
    val_500k = np.ascontiguousarray(d_bpe["val_500k_ids"], dtype=np.uint16)
    val_500k_bytes = int(d_bpe["val_500k_bytes"])

    st = np.load(data_dir / "v28_struct_tables.npz")
    cls_tok = np.ascontiguousarray(st["tok_to_cls"], dtype=np.uint8)
    loc_tok = np.ascontiguousarray(st["tok_to_loc"], dtype=np.uint8)
    cls_off = np.ascontiguousarray(st["cls_off"], dtype=np.uint16)
    cls_sizes = np.ascontiguousarray(np.diff(cls_off), dtype=np.uint16)
    pos_tok = np.ascontiguousarray(st["pos_tok"], dtype=np.uint8)
    mh_bits = np.ascontiguousarray(st["mh_bits"], dtype=np.uint8)
    is_glue = np.ascontiguousarray(st["is_glue"], dtype=np.uint8)
    rare_tok = np.ascontiguousarray(st["rare_tok"], dtype=np.uint8)

    # Reconstruct exact cls-packed member table
    cls_members = np.zeros(V, dtype=np.uint16)
    slots = cls_off[cls_tok].astype(np.int64) + loc_tok.astype(np.int64)
    cls_members[slots] = np.arange(V, dtype=np.uint16)

    feat_table = np.ascontiguousarray(build_mh_lex_bloom_table(mh_bits, is_glue), dtype=np.uint16)
    mem_codes = build_v30_delta_mem_codes(V, cls_tok, cls_members, seed=3001)

    def _make_wrd_off(ids: np.ndarray) -> np.ndarray:
        wo = np.zeros(len(ids) + 1, dtype=np.uint64)
        wo[1:] = np.cumsum(cls_sizes[cls_tok[ids]].astype(np.uint64))
        return wo

    return {
        "V": V, "vocab": vocab, "nl_id": nl_id,
        "val_100k": val_100k, "val_100k_bytes": val_100k_bytes, "wo_100k": _make_wrd_off(val_100k),
        "val_500k": val_500k, "val_500k_bytes": val_500k_bytes, "wo_500k": _make_wrd_off(val_500k),
        "cls_tok": cls_tok, "loc_tok": loc_tok, "cls_off": cls_off, "cls_sizes": cls_sizes,
        "cls_members": cls_members,
        "pos_tok": pos_tok, "mh_bits": mh_bits, "is_glue": is_glue, "rare_tok": rare_tok,
        "feat_table": feat_table, "N_in": 512, "K_in": int(feat_table.shape[1]),
        "mem_codes": mem_codes, "exp_lut": np.ascontiguousarray(EXP_LUT_NP, dtype=np.int32),
    }


class LeanLexicalAnchor:
    """
    Optional 10% Top-Frequency Lexical Anchor (`<= 2.0 MB` at 16 MB or `<= 6.0 MB` at 64 MB).
    Trains ONLY the top-frequency Stage-1 + Stage-2 bigram/trigram clauses on GPU in ~3-15s
    and packs them strictly within `anchor_budget_mb` so `v30` can run as a 90%/10% hybrid control.
    """

    def __init__(self, data_dir: Path, scale: str, env: dict[str, Any], anchor_budget_mb: float, arch: str = "native"):
        from v28_scaling_law_suite import (
            _quantize_q2_to_i8,
            build_open_ht_v28,
            ensure_cuda_so,
            ensure_prefilter_so,
        )

        self.lib_pf = ensure_prefilter_so()
        self.lib_cu = ensure_cuda_so(arch=arch)
        self.env = env
        V = env["V"]
        cls_tok, loc_tok, cls_off, cls_sizes = env["cls_tok"], env["loc_tok"], env["cls_off"], env["cls_sizes"]
        pos_tok, mh_bits = env["pos_tok"], env["mh_bits"]

        cl = np.load(data_dir / f"clauses_{scale}.npz")
        s1_keys_all, s1_hits_all = cl["s1_keys"], cl["s1_hits"]
        s2_keys_all, s2_hits_all = cl["s2_keys"], cl["s2_hits"]

        # Keep ONLY top-frequency clauses proportional to anchor_budget_mb (fits 100% hot in L2!)
        k_s1 = min(len(s1_keys_all), max(2048, int(anchor_budget_mb * 3500)))
        k_s2 = min(len(s2_keys_all), max(8192, int(anchor_budget_mb * 14000)))
        top1 = np.argsort(-s1_hits_all)[:k_s1]
        top2 = np.argsort(-s2_hits_all)[:k_s2]
        self.s1_keys = np.ascontiguousarray(s1_keys_all[top1], dtype=np.uint64)
        self.s2_keys = np.ascontiguousarray(s2_keys_all[top2], dtype=np.uint64)
        self.n_C_cls, self.n_C_wrd = len(self.s1_keys), len(self.s2_keys)
        self.ht1_k, self.ht1_v, self.ht1_m = build_open_ht_v28(self.lib_pf, self.s1_keys)
        self.ht2_k, self.ht2_v, self.ht2_m = build_open_ht_v28(self.lib_pf, self.s2_keys)

        s2_yc = (self.s2_keys & np.uint64(255)).astype(np.int32)
        self.wrd_row_off = np.zeros(self.n_C_wrd + 1, dtype=np.uint64)
        self.wrd_row_off[1:] = np.cumsum(cls_sizes[s2_yc].astype(np.uint64))
        self.n_W_wrd = int(self.wrd_row_off[-1])

        # Hot-clause routing (every clause in top-16k uses exact WAVE=4096 Q8 synchronous averaging!)
        n_hot1 = min(16384, self.n_C_cls)
        hot1_cids = np.arange(n_hot1, dtype=np.uint32)
        hot1_slot = np.full(self.n_C_cls, -1, dtype=np.int32)
        hot1_slot[:n_hot1] = np.arange(n_hot1, dtype=np.int32)
        n_hot2 = min(16384, self.n_C_wrd)
        hot2_cids = np.arange(n_hot2, dtype=np.uint32)
        hot2_slot = np.full(self.n_C_wrd, -1, dtype=np.int32)
        hot2_slot[:n_hot2] = np.arange(n_hot2, dtype=np.int32)
        hot2_off = np.zeros(n_hot2 + 1, dtype=np.uint32)
        hot2_off[1:] = np.cumsum(cls_sizes[s2_yc[:n_hot2]].astype(np.uint32))
        hot2_elems = int(hot2_off[-1])

        n_st = 136
        W_cls = np.zeros((self.n_C_cls, 256), dtype=np.int16)
        W_mh1 = np.zeros((640, 256), dtype=np.int16)
        W_cs  = np.zeros((n_st, 256), dtype=np.int16)
        bias_c = np.zeros(256, dtype=np.int32)
        w_ec   = np.zeros(5, dtype=np.int32)
        ec_cap = np.array([128, 128, 96, 64, 48], dtype=np.int32)

        W_wrd = np.zeros(self.n_W_wrd, dtype=np.int16)
        W_mh2 = np.zeros((640, V), dtype=np.int16)
        W_ws  = np.zeros((n_st, V), dtype=np.int16)
        bias_w = np.zeros(V, dtype=np.int32)
        w_ew   = np.zeros(5, dtype=np.int32)
        ew_cap = np.array([192, 160, 128, 96, 64], dtype=np.int32)

        ids_all = np.fromfile(data_dir / f"train_{scale}.u16", dtype=np.uint16)
        N_all = len(ids_all)
        shard_toks = 4_000_000
        t0 = time.time()
        for ep, (step, l1_ep) in enumerate([(12, 2), (4, 1)]):
            for s0 in range(0, N_all, shard_toks):
                s1 = min(N_all, s0 + shard_toks)
                l1_this_shard = l1_ep if (s1 >= N_all) else 0
                sh_ids = np.ascontiguousarray(ids_all[s0:s1], dtype=np.uint16)
                ns = len(sh_ids)
                cids, ccnt, wids, wcnt = self._map_clauses(sh_ids)
                st_bits = np.zeros((ns, 12), dtype=np.uint8)
                st_cnt  = np.zeros(ns, dtype=np.uint8)
                e_tok   = np.zeros((ns, 4), dtype=np.uint16)
                e_ch    = np.zeros((ns, 4), dtype=np.uint8)
                e_cnt   = np.zeros(ns, dtype=np.uint8)
                perm = np.ascontiguousarray(np.random.default_rng(3080 + ep * 37 + s0).permutation(ns), dtype=np.uint32)
                rc = self.lib_cu.v28_cuda_v20_pass1_minibatch_epoch(
                    ns, ns, V, self.n_C_cls, self.n_C_wrd, self.n_W_wrd, n_st, 14, 9, 4,
                    n_hot1, n_hot2, hot2_elems, 0, l1_this_shard,
                    _cptr(perm), _cptr(sh_ids), _cptr(mh_bits), _cptr(cls_tok), _cptr(loc_tok),
                    _cptr(cls_off), _cptr(cids), _cptr(ccnt), _cptr(wids), _cptr(wcnt),
                    _cptr(self.wrd_row_off), _cptr(st_bits), _cptr(st_cnt), _cptr(e_tok), _cptr(e_ch), _cptr(e_cnt),
                    _cptr(env["exp_lut"]), len(env["exp_lut"]),
                    _cptr(hot1_slot), _cptr(hot1_cids), _cptr(hot2_slot), _cptr(hot2_cids), _cptr(hot2_off),
                    _cptr(W_cls), _cptr(W_mh1), _cptr(W_cs), _cptr(bias_c), _cptr(w_ec), _cptr(ec_cap),
                    _cptr(W_wrd), _cptr(W_mh2), _cptr(W_ws), _cptr(bias_w), _cptr(w_ew), _cptr(ew_cap),
                    step, step, max(1, step // 2), max(1, step // 2), 508, ctypes.c_uint64(3090 + ep * 11 + s0),
                )
                assert rc == 0

        # Quantize & exact-pack strictly <= anchor_budget_mb (zero W_mh2/W_ws/W_cs overhead -> pure n-gram anchor!)
        Wc8 = _quantize_q2_to_i8(W_cls)
        Ww8 = _quantize_q2_to_i8(W_wrd)
        avail_bytes = max(65536, int(anchor_budget_mb * 1024 * 1024) - 4 * (256 + V))
        row_max_c = np.max(np.abs(Wc8), axis=1)
        row_max_w = np.maximum.reduceat(np.abs(Ww8), self.wrd_row_off[:-1].astype(np.int64))
        hist_nnz = np.bincount(np.abs(Wc8).ravel(), minlength=128) + np.bincount(np.abs(Ww8).ravel(), minlength=128)
        hist_hdr = np.bincount(row_max_c, minlength=128) + np.bincount(row_max_w, minlength=128)
        thr = 127
        for cand in range(1, 128):
            bytes_est = int(hist_nnz[cand:].sum()) * 2 + int(hist_hdr[cand:].sum()) * 4
            if bytes_est <= avail_bytes:
                thr = cand
                break
        self.Wc_i8 = np.ascontiguousarray(np.where(np.abs(Wc8) >= thr, Wc8, 0), dtype=np.int8)
        self.Ww_i8 = np.ascontiguousarray(np.where(np.abs(Ww8) >= thr, Ww8, 0), dtype=np.int8)
        self.Wmh1_i8 = np.zeros((640, 256), dtype=np.int8)
        self.Wmh2_i8 = np.zeros((640, V), dtype=np.int8)
        self.Wcs_i8  = np.zeros((n_st, 256), dtype=np.int8)
        self.Wws_i8  = np.zeros((n_st, V), dtype=np.int8)
        self.bias_c  = bias_c
        self.bias_w  = bias_w
        self.w_ec    = np.zeros(5, dtype=np.int32)
        self.w_ew    = np.zeros(5, dtype=np.int32)
        self.n_st    = n_st

        nnz = int(np.count_nonzero(self.Wc_i8)) + int(np.count_nonzero(self.Ww_i8))
        hdr = int(np.count_nonzero(row_max_c >= thr)) + int(np.count_nonzero(row_max_w >= thr))
        self.actual_bytes = nnz * 2 + hdr * 4 + 4 * (256 + V)
        print(
            f"    [Lean Anchor {scale}] Packed {self.actual_bytes / (1024*1024):.2f} / {anchor_budget_mb:.2f} MB "
            f"(thr={thr}, active_cl={hdr:,}, nnz={nnz:,}) in {time.time() - t0:.1f}s",
            flush=True,
        )

    def _map_clauses(self, sh_ids: np.ndarray):
        ns = len(sh_ids)
        sh_top = np.full(ns, 255, dtype=np.uint8)
        cids = np.empty((ns, 14), dtype=np.uint32)
        ccnt = np.empty(ns, dtype=np.uint8)
        wids = np.empty((ns, 9), dtype=np.uint32)
        wcnt = np.empty(ns, dtype=np.uint8)
        self.lib_pf.v28_map_stream_stage1_c(
            ns, _cptr(sh_ids), _cptr(self.env["cls_tok"]), _cptr(self.env["pos_tok"]), _cptr(sh_top),
            _cptr(self.ht1_k), _cptr(self.ht1_v), ctypes.c_uint64(self.ht1_m), _cptr(cids), _cptr(ccnt),
        )
        self.lib_pf.v28_map_stream_stage2_c(
            ns, _cptr(sh_ids), _cptr(self.env["cls_tok"]), _cptr(self.env["pos_tok"]), _cptr(sh_top),
            _cptr(self.env["cls_sizes"]), _cptr(self.ht2_k), _cptr(self.ht2_v), ctypes.c_uint64(self.ht2_m),
            _cptr(wids), _cptr(wcnt), None, None,
        )
        return cids, ccnt, wids, wcnt

    def extract_base(self, sh_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ns = len(sh_ids)
        cids, ccnt, wids, wcnt = self._map_clauses(sh_ids)
        wo = np.zeros(ns + 1, dtype=np.uint64)
        wo[1:] = np.cumsum(self.env["cls_sizes"][self.env["cls_tok"][sh_ids]].astype(np.uint64))
        bcls = np.empty((ns, 256), dtype=np.int16)
        bwrd = np.empty(int(wo[-1]), dtype=np.int16)
        stb = np.zeros((ns, 12), dtype=np.uint8)
        stc = np.zeros(ns, dtype=np.uint8)
        et  = np.zeros((ns, 4), dtype=np.uint16)
        ec  = np.zeros((ns, 4), dtype=np.uint8)
        ecn = np.zeros(ns, dtype=np.uint8)
        rc = self.lib_cu.v28_cuda_extract_v20_stage12_base(
            ns, self.env["V"], self.n_C_cls, self.n_C_wrd, self.n_W_wrd, self.n_st, 0, 0, 0,
            14, 9, 0, 0, 4, 0, 0,
            _cptr(sh_ids), _cptr(self.env["mh_bits"]), _cptr(self.env["cls_tok"]),
            _cptr(self.env["loc_tok"]), _cptr(self.env["cls_off"]), _cptr(wo),
            _cptr(cids), _cptr(ccnt), _cptr(wids), _cptr(wcnt), None, None, None, None,
            _cptr(stb), _cptr(stc), _cptr(et), _cptr(ec), _cptr(ecn),
            None, None, None, None,
            _cptr(self.Wc_i8), _cptr(self.Wmh1_i8), _cptr(self.Wcs_i8), None, None,
            _cptr(self.Ww_i8), _cptr(self.wrd_row_off), _cptr(self.Wmh2_i8), _cptr(self.Wws_i8), None, None,
            *([None, None, None, 0] * 9),
            _cptr(self.bias_c), _cptr(self.w_ec), None, None, None,
            _cptr(self.bias_w), _cptr(self.w_ew), None, None, None,
            _cptr(bcls), _cptr(bwrd),
        )
        assert rc == 0
        return bcls, bwrd, wo


def save_v30_int8_ckpt(
    ckpt_path: Path,
    mod: V30DeepCompositionalModule,
    meta: dict[str, Any],
) -> None:
    """Save compact quantized int8/int32 inference weights + config metadata (.npz, ~16/62 MB)."""
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    q = mod.export_quantized_int8()
    full_meta = {
        "N_in": mod.N_in, "K_in": mod.K_in, "V_cls": mod.V_cls, "V_wrd": mod.V_wrd,
        "n_layers": mod.n_layers, "H": mod.H, "H_s2": mod.H_s2,
        "use_tok_emb": mod.use_tok_emb, "n_mem_heads": mod.n_mem_heads,
        "delta_overwrite": mod.delta_overwrite,
        "in_u_sh": mod.in_u_sh, "in_g_rsh": mod.in_g_rsh,
        "rec_u_rsh": mod.rec_u_rsh, "rec_g_rsh": mod.rec_g_rsh,
        "up_u_rsh": mod.up_u_rsh, "up_g_rsh": mod.up_g_rsh,
        "out_cls_rsh": mod.out_cls_rsh, "out_wrd_rsh": mod.out_wrd_rsh,
        "ternary_mode": mod.ternary_mode, "density_shift": mod.density_shift,
        "t_init": mod.t_init, "t_min": mod.t_min, "t_max": mod.t_max,
        **meta,
    }
    np.savez(ckpt_path, meta_json=np.array(json.dumps(full_meta)), **q)
    mb = ckpt_path.stat().st_size / (1024.0 * 1024.0)
    print(f"    [Ckpt] Saved quantized int8 checkpoint -> {ckpt_path} ({mb:.2f} MB)", flush=True)


def train_and_eval_v30_run(
    lib_cpu,
    lib_cu,
    env: dict[str, Any],
    data_dir: Path,
    scale: str,
    cfg: dict[str, Any],
    anchor: LeanLexicalAnchor | None = None,
    shard_toks: int = 4_000_000,
    batch_chunks: int = 128,
    chunk_len: int = 256,
    epochs_50m: int = 3,
    seed: int = 3000,
    eval_every_shards: int = 16,
    save_ckpt_path: Path | None = None,
) -> dict[str, Any]:
    """Train one full v30 configuration on GPU across shards with smooth integer step annealing & eval."""
    ids_all = np.fromfile(data_dir / f"train_{scale}.u16", dtype=np.uint16)
    N_all = len(ids_all)
    n_epochs = epochs_50m if N_all <= 20_000_000 else 1

    mod = V30DeepCompositionalModule(
        lib_cpu, N_in=env["N_in"], K_in=env["K_in"], V_cls=256, V_wrd=env["V"],
        n_layers=cfg["n_layers"], H=cfg["H"], H_s2=cfg["H_s2"],
        use_tok_emb=cfg.get("use_tok_emb", 1),
        n_mem_heads=cfg["n_mem_heads"],
        delta_overwrite=cfg["delta_mode"],
        seed=seed,
        ternary_mode=cfg.get("ternary_mode", 0),
        density_shift=cfg.get("density_shift", 2),
        t_init=cfg.get("t_init", None),
        t_min=cfg.get("t_min", 2),
        t_max=cfg.get("t_max", 248),
        shift_adj=cfg.get("shift_adj", None),
        dfa_mode=cfg.get("dfa_mode", 0),
        dfa_rsh=cfg.get("dfa_rsh", None),
        dfa_kind=cfg.get("dfa_kind", "ternary"),
    )
    if cfg.get("out_cls_rsh") is not None:
        mod.out_cls_rsh = int(cfg["out_cls_rsh"])
    base_dfa_mode, base_dfa_rsh = mod.dfa_mode, mod.dfa_rsh
    dfa_anneal = bool(cfg.get("dfa_anneal", False))
    anchor_bytes = anchor.actual_bytes if anchor is not None else 0
    actual_mb = mod.footprint_bytes(include_fixed_tables=True, extra_anchor_bytes=anchor_bytes) / (1024.0 * 1024.0)
    local_mode = int(cfg["local_mode"])
    solo_scale = 1.0 if anchor is None else 0.70

    # Pre-extract optional anchor base on Val-100KB once so mid-epoch Val-100K evals are instant (~50ms)
    bc100 = bw100 = bc500 = bw500 = None
    if anchor is not None:
        bc100, bw100, _ = anchor.extract_base(env["val_100k"])
        bc500, bw500, _ = anchor.extract_base(env["val_500k"])

    # Precompute total shard steps for smooth pure-integer cosine-like step annealing
    n_shards = (N_all + shard_toks - 1) // shard_toks
    total_passes = n_epochs * n_shards
    val_100k_curve: list[dict[str, Any]] = []

    def _steps_for_progress(prog: float) -> tuple[int, int, int, int, int, int]:
        # Smooth 4-stage pure-integer schedule (mirrors neural 10x cosine decay!)
        if prog < 0.35:
            sc, sw, sg, sm = 28, 24, 14, 20
        elif prog < 0.65:
            sc, sw, sg, sm = 18, 16, 10, 14
        elif prog < 0.85:
            sc, sw, sg, sm = 10, 9, 6, 8
        else:
            sc, sw, sg, sm = 6, 5, 3, 5
        sc = max(2, int(round(sc * solo_scale)))
        sw = max(2, int(round(sw * solo_scale)))
        sg = max(2, int(round(sg * solo_scale)))
        sm = max(2, int(round(sm * solo_scale)))
        return sc, sc, sw, sg, sw, sm

    def _eval_val100k_mid(ep_idx: int, si_1: int, toks_seen: int, s_cls: int, s_w: int, elapsed_s: float) -> None:
        oc_m, ow_m, _ = eval_v30_stream_gpu(
            lib_cu, mod, env["val_100k"], env["feat_table"], env["cls_tok"], env["cls_off"], env["wo_100k"],
            mem_codes=env["mem_codes"],
        )
        ev_m = eval_bpb_from_logits(
            oc_m, ow_m, env["val_100k"], env["val_100k_bytes"],
            env["cls_tok"], env["loc_tok"], env["cls_sizes"], env["wo_100k"], bc100, bw100,
        )
        pt = {
            "epoch": ep_idx + 1, "shard": si_1, "n_shards": n_shards,
            "toks_seen": int(toks_seen), "step_cls": int(s_cls), "step_w": int(s_w),
            "val_100k_bpb": round(ev_m["bpb_cal"], 4),
            "val_100k_nat96_bpb": round(ev_m["bpb_nat96"], 4),
            "val_100k_cls_bpb": round(ev_m["cls_bpb"], 4),
            "val_100k_wrd_bpb": round(ev_m["wrd_bpb"], 4),
            "val_100k_top1": round(ev_m["top1"], 2),
            "elapsed_sec": round(elapsed_s, 1),
        }
        val_100k_curve.append(pt)
        print(
            f"      [Val-100K @ shard {si_1:2d}/{n_shards} ({toks_seen/1e6:5.1f}M toks, step={s_cls}/{s_w})] "
            f"BPB={ev_m['bpb_cal']:.4f} (nat96={ev_m['bpb_nat96']:.4f}, "
            f"Cls {ev_m['cls_bpb']:.4f}+Wrd {ev_m['wrd_bpb']:.4f}, T1={ev_m['top1']:.2f}%) | {elapsed_s/60.0:4.1f} min",
            flush=True,
        )

    t_start = time.time()
    last_stats: dict[str, Any] = {}
    if local_mode == 0 and mod.n_layers > 1:
        # Greedy freeze: train layer 0..L-1 sequentially
        pass_idx = 0
        total_g = (max(1, n_epochs - 1) + (mod.n_layers - 1)) * n_shards
        for al in range(mod.n_layers):
            ep_l = max(1, n_epochs - 1) if al == 0 else 1
            for ep in range(ep_l):
                for si, s0 in enumerate(range(0, N_all, shard_toks)):
                    s1 = min(N_all, s0 + shard_toks)
                    sh_ids = np.ascontiguousarray(ids_all[s0:s1], dtype=np.uint16)
                    ns = len(sh_ids)
                    ch_off = np.arange(0, ns, chunk_len, dtype=np.int32)
                    if ch_off[-1] != ns:
                        ch_off = np.append(ch_off, ns).astype(np.int32)
                    nc = len(ch_off) - 1
                    cord = np.ascontiguousarray(np.random.default_rng(3200 + al * 97 + ep * 31 + si).permutation(nc), dtype=np.int32)
                    bc = bw = wo = None
                    if anchor is not None:
                        bc, bw, wo = anchor.extract_base(sh_ids)
                    prog = float(pass_idx) / max(1, total_g)
                    s_cls, s_wrd, s_w, s_g, s_tok, s_mem = _steps_for_progress(prog)
                    last_stats = train_v30_epoch_gpu(
                        lib_cu, mod, ch_off, cord, sh_ids, env["cls_tok"], env["loc_tok"],
                        env["cls_off"], wo, bc, bw, env["feat_table"], env["exp_lut"],
                        mem_codes=env["mem_codes"], local_mode=0, active_layer=al,
                        batch_chunks=batch_chunks, step_cls=s_cls, step_wrd=s_wrd,
                        step_w=s_w, step_g=s_g, step_tok=s_tok, step_mem=s_mem,
                    )
                    pass_idx += 1
    else:
        pass_idx = 0
        for ep in range(n_epochs):
            t_ep = time.time()
            ep_fires = 0
            ep_steps = 0
            for si, s0 in enumerate(range(0, N_all, shard_toks)):
                s1 = min(N_all, s0 + shard_toks)
                sh_ids = np.ascontiguousarray(ids_all[s0:s1], dtype=np.uint16)
                ns = len(sh_ids)
                ch_off = np.arange(0, ns, chunk_len, dtype=np.int32)
                if ch_off[-1] != ns:
                    ch_off = np.append(ch_off, ns).astype(np.int32)
                nc = len(ch_off) - 1
                cord = np.ascontiguousarray(np.random.default_rng(3300 + ep * 97 + si).permutation(nc), dtype=np.int32)
                bc = bw = wo = None
                if anchor is not None:
                    bc, bw, wo = anchor.extract_base(sh_ids)
                prog = float(pass_idx) / max(1, total_passes)
                s_cls, s_wrd, s_w, s_g, s_tok, s_mem = _steps_for_progress(prog)
                if dfa_anneal and base_dfa_mode > 0:
                    if prog < 0.25:
                        mod.dfa_mode, mod.dfa_rsh = base_dfa_mode, base_dfa_rsh
                    elif prog < 0.50:
                        mod.dfa_mode, mod.dfa_rsh = base_dfa_mode, base_dfa_rsh + 1
                    elif prog < 0.75:
                        mod.dfa_mode, mod.dfa_rsh = base_dfa_mode, base_dfa_rsh + 2
                    else:
                        mod.dfa_mode, mod.dfa_rsh = 0, base_dfa_rsh + 2
                last_stats = train_v30_epoch_gpu(
                    lib_cu, mod, ch_off, cord, sh_ids, env["cls_tok"], env["loc_tok"],
                    env["cls_off"], wo, bc, bw, env["feat_table"], env["exp_lut"],
                    mem_codes=env["mem_codes"], local_mode=local_mode, active_layer=0,
                    batch_chunks=batch_chunks, step_cls=s_cls, step_wrd=s_wrd,
                    step_w=s_w, step_g=s_g, step_tok=s_tok, step_mem=s_mem,
                )
                ep_fires += int(last_stats.get("total_fires", 0))
                ep_steps += int(last_stats.get("latch_steps", 0))
                pass_idx += 1
                si_1 = si + 1
                if n_shards >= 8 and (si_1 % max(1, n_shards // 4) == 0 or si_1 == n_shards):
                    el = time.time() - t_ep
                    tps = s1 / max(1e-6, el)
                    tinfo = ""
                    if mod.ternary_mode > 0 and last_stats:
                        tinfo = f" | dens={last_stats['density_pct']:4.1f}% dead={last_stats['dead_latches']} meanT={last_stats['mean_T']:5.1f}"
                    print(f"      shard {si_1:2d}/{n_shards} (step={s_cls}/{s_w}) | {tps/1e3:6.1f}k tok/s | {el:5.1f}s{tinfo}", flush=True)
                if eval_every_shards > 0 and n_shards >= eval_every_shards and (si_1 % eval_every_shards == 0) and (si_1 < n_shards):
                    _eval_val100k_mid(ep, si_1, ep * N_all + s1, s_cls, s_w, time.time() - t_start)
            ep_s = time.time() - t_ep
            ep_tinfo = ""
            if last_stats:
                ep_dens = (100.0 * ep_fires / ep_steps) if ep_steps > 0 else 0.0
                ep_tinfo = (
                    f" | dens={last_stats['density_pct']:4.1f}% (ep={ep_dens:4.1f}%) "
                    f"dead={last_stats['dead_latches']}/{last_stats['total_latches']} meanT={last_stats['mean_T']:5.1f}"
                )
            print(f"    ep {ep+1}/{n_epochs} done in {ep_s:.1f}s ({N_all / max(1e-6, ep_s) / 1e3:.1f}k tok/s){ep_tinfo}", flush=True)

    train_sec = time.time() - t_start

    # Fast GPU bit-exact int8 streaming evaluation on Val-100KB and Val-500KB!
    oc100, ow100, us100 = eval_v30_stream_gpu(
        lib_cu, mod, env["val_100k"], env["feat_table"], env["cls_tok"], env["cls_off"], env["wo_100k"],
        mem_codes=env["mem_codes"],
    )
    ev100 = eval_bpb_from_logits(
        oc100, ow100, env["val_100k"], env["val_100k_bytes"],
        env["cls_tok"], env["loc_tok"], env["cls_sizes"], env["wo_100k"], bc100, bw100,
    )
    oc500, ow500, us500 = eval_v30_stream_gpu(
        lib_cu, mod, env["val_500k"], env["feat_table"], env["cls_tok"], env["cls_off"], env["wo_500k"],
        mem_codes=env["mem_codes"],
    )
    ev500 = eval_bpb_from_logits(
        oc500, ow500, env["val_500k"], env["val_500k_bytes"],
        env["cls_tok"], env["loc_tok"], env["cls_sizes"], env["wo_500k"], bc500, bw500,
    )

    if val_100k_curve:
        val_100k_curve.append({
            "epoch": n_epochs, "shard": n_shards, "n_shards": n_shards,
            "toks_seen": int(n_epochs * N_all), "step_cls": 6, "step_w": 5,
            "val_100k_bpb": round(ev100["bpb_cal"], 4),
            "val_100k_nat96_bpb": round(ev100["bpb_nat96"], 4),
            "val_100k_cls_bpb": round(ev100["cls_bpb"], 4),
            "val_100k_wrd_bpb": round(ev100["wrd_bpb"], 4),
            "val_100k_top1": round(ev100["top1"], 2),
            "elapsed_sec": round(train_sec, 1),
        })

    res = {
        "scale": scale,
        "train_tokens": int(N_all),
        "actual_mb": round(actual_mb, 3),
        "params": mod.weight_param_count(),
        "quant": "int8",
        "val_100k_bpb": round(ev100["bpb_cal"], 4),
        "val_100k_nat96_bpb": round(ev100["bpb_nat96"], 4),
        "val_100k_cls_bpb": round(ev100["cls_bpb"], 4),
        "val_100k_wrd_bpb": round(ev100["wrd_bpb"], 4),
        "val_100k_top1": round(ev100["top1"], 2),
        "val_500k_bpb": round(ev500["bpb_cal"], 4),
        "val_500k_nat96_bpb": round(ev500["bpb_nat96"], 4),
        "val_500k_top1": round(ev500["top1"], 2),
        "decode_us_tok": round(min(us100, us500), 1),
        "train_sec": round(train_sec, 1),
        "v30_cfg": dict(cfg),
        "anchor_mb": round(anchor_bytes / (1024.0 * 1024.0), 3),
    }
    if val_100k_curve:
        res["val_100k_curve"] = val_100k_curve
    if last_stats:
        res["v31_stats"] = {
            "final_shard_density_pct": round(float(last_stats["density_pct"]), 3),
            "final_shard_dead_latches": int(last_stats["dead_latches"]),
            "total_latches": int(last_stats["total_latches"]),
            "mean_T": round(float(last_stats["mean_T"]), 3),
            "min_T": int(mod.T_thr.min()) if mod.ternary_mode == 1 else 0,
            "max_T": int(mod.T_thr.max()) if mod.ternary_mode == 1 else 0,
            "shifts": {
                "rec_u": mod.rec_u_rsh, "rec_g": mod.rec_g_rsh,
                "up_u": mod.up_u_rsh, "up_g": mod.up_g_rsh,
                "out_cls": mod.out_cls_rsh, "out_wrd": mod.out_wrd_rsh,
            },
        }

    if save_ckpt_path is not None:
        save_v30_int8_ckpt(save_ckpt_path, mod, {
            "scale": scale, "actual_mb": res["actual_mb"],
            "val_100k_bpb": res["val_100k_bpb"], "val_500k_bpb": res["val_500k_bpb"],
            "v30_cfg": dict(cfg),
        })
    return res


# =============================================================================
# 3. MODE: gate_50m (3-CHECK EQUAL-BYTE 16 MB FINEWEB-EDU ABLATION GATE)
# =============================================================================

def run_gate_50m(data_dir: Path, out_dir: Path, arch: str = "native", epochs_50m: int = 3) -> None:
    print("=" * 82)
    print(f"[v30] MODE: gate_50m | Fast 50m (13.06M tok) <= 16.00 MB Equal-Byte Ablation Gate")
    print("=" * 82)
    gate_dir = out_dir / "v30_gate_50m"
    gate_dir.mkdir(parents=True, exist_ok=True)
    lib_cpu = load_v30_kernel()
    lib_cu = ensure_v30_cuda_so(arch=arch)
    env = load_v28_cached_env(data_dir)

    def _run_or_load(key: str, label: str, cfg: dict[str, Any], anchor: LeanLexicalAnchor | None = None) -> dict[str, Any]:
        fp = gate_dir / f"{key}.json"
        if fp.exists():
            res = json.loads(fp.read_text())
            print(
                f"  [Resume] {label:38s} | {res['actual_mb']:5.2f} MB | "
                f"Val-100K={res['val_100k_bpb']:.4f} (T1={res['val_100k_top1']:5.2f}%) | "
                f"Val-500K={res['val_500k_bpb']:.4f} | {res['train_sec']:5.1f}s",
                flush=True,
            )
            return res
        print(f"\n  >>> Running [{key}] {label} ...", flush=True)
        res = train_and_eval_v30_run(lib_cpu, lib_cu, env, data_dir, "50m", cfg, anchor=anchor, epochs_50m=epochs_50m)
        res["key"] = key
        res["label"] = label
        res["budget_mb"] = 16
        fp.write_text(json.dumps(res, indent=2))
        print(
            f"  [Done]   {label:38s} | {res['actual_mb']:5.2f} MB | "
            f"Val-100K={res['val_100k_bpb']:.4f} (nat96={res['val_100k_nat96_bpb']:.4f}, "
            f"Cls {res['val_100k_cls_bpb']:.4f}+Wrd {res['val_100k_wrd_bpb']:.4f}, T1={res['val_100k_top1']:5.2f}%) | "
            f"Val-500K={res['val_500k_bpb']:.4f} | {res['train_sec']:5.1f}s",
            flush=True,
        )
        return res

    # --- CHECK 1: Width vs. Local-Loss Depth (100% Compositional, ~15.5 MB, 16H Hybrid-Delta) ---
    print("\n--- [Check 1/3] Width vs. Local-Loss Depth (100% Compositional, 0 n-grams, <=16 MB) ---")
    c1_specs = [
        ("c1_1L_wide",  "v30-A 1L-Wide  (H=1024, Hs2=800)",       dict(preset="1L", n_layers=1, H=1024, H_s2=800, local_mode=2, n_mem_heads=16, delta_mode=2)),
        ("c1_2L_joint", "v30-B 2L-Joint (H=768,  Hs2=480)",       dict(preset="2L", n_layers=2, H=768,  H_s2=480, local_mode=2, n_mem_heads=16, delta_mode=2)),
        ("c1_4L_joint", "v30-B 4L-Joint (H=512,  Hs2=304)",       dict(preset="4L", n_layers=4, H=512,  H_s2=304, local_mode=2, n_mem_heads=16, delta_mode=2)),
        ("c1_4L_greed", "v30-B 4L-Greed (H=512,  Hs2=304, frz)",  dict(preset="4L", n_layers=4, H=512,  H_s2=304, local_mode=0, n_mem_heads=16, delta_mode=2)),
        ("c1_4L_casc",  "v30-B 4L-Casc  (H=512,  Hs2=304, casc)", dict(preset="4L", n_layers=4, H=512,  H_s2=304, local_mode=1, n_mem_heads=16, delta_mode=2)),
    ]
    c1_res = [_run_or_load(k, lbl, cfg) for k, lbl, cfg in c1_specs]
    best_c1 = min(c1_res, key=lambda r: r["val_500k_bpb"])
    base_cfg = dict(best_c1["v30_cfg"])
    print(f"\n  => Check 1 Winner: {best_c1['label']} (Val-500K BPB = {best_c1['val_500k_bpb']:.4f})")

    # --- CHECK 2: Isolated Multi-Head Bipolar-Delta Fast-Weight Memory (0 / 8 / 16 / 32 KB SRAM) ---
    print("\n--- [Check 2/3] Isolated Fast-Weight Memory Ablation (0/8/16/32 KB SRAM on Check-1 Winner) ---")
    c2_specs = [
        ("c2_mem_0H",       "v30-C  0H ( 0 KB SRAM, no mem)",    {**base_cfg, "n_mem_heads": 0,  "delta_mode": 2}),
        ("c2_mem_4H",       "v30-C  4H ( 8 KB Hybrid-Delta)",    {**base_cfg, "n_mem_heads": 4,  "delta_mode": 2}),
        ("c2_mem_8H",       "v30-C  8H (16 KB Hybrid-Delta)",    {**base_cfg, "n_mem_heads": 8,  "delta_mode": 2}),
        ("c2_mem_16H_hard", "v30-C 16H (32 KB Hard-Delta)",      {**base_cfg, "n_mem_heads": 16, "delta_mode": 1}),
        ("c2_mem_16H_hebb", "v30-C 16H (32 KB Hebbian ctrl)",    {**base_cfg, "n_mem_heads": 16, "delta_mode": 0}),
    ]
    c2_res = [_run_or_load(k, lbl, cfg) for k, lbl, cfg in c2_specs] + [best_c1]
    best_c2 = min(c2_res, key=lambda r: r["val_500k_bpb"])
    win_mem_cfg = dict(best_c2["v30_cfg"])
    print(f"\n  => Check 2 Winner: {best_c2['label']} (Val-500K BPB = {best_c2['val_500k_bpb']:.4f})")

    # --- CHECK 3: 100% Compositional vs. 90% Compositional + 10% Lean Top-Freq Lexical Anchor ---
    print("\n--- [Check 3/3] 100% Compositional vs. 90%/10% Lean Lexical Anchor (<= 16.00 MB) ---")
    anchor_50m = LeanLexicalAnchor(data_dir, "50m", env, anchor_budget_mb=2.0, arch=arch)
    # Trim H_s2 by ~2.0 MB (= 256 / L) so 90% v30 + 10% anchor fits strictly <= 15.95 MB!
    trim_s2 = ((256 // win_mem_cfg["n_layers"]) // 4) * 4
    hyb_cfg = {**win_mem_cfg, "H_s2": max(64, win_mem_cfg["H_s2"] - trim_s2)}
    res_hyb = _run_or_load("c3_hybrid_90_10", "v30-Hyb 90% Compositional + 10% Anchor", hyb_cfg, anchor=anchor_50m)

    overall = min([best_c2, res_hyb], key=lambda r: r["val_500k_bpb"])
    winner = {
        "preset": overall["v30_cfg"]["preset"],
        "local_mode": overall["v30_cfg"]["local_mode"],
        "n_mem_heads": overall["v30_cfg"]["n_mem_heads"],
        "delta_mode": overall["v30_cfg"]["delta_mode"],
        "use_anchor_10pct": (overall["key"] == "c3_hybrid_90_10"),
        "gate_val_100k_bpb": overall["val_100k_bpb"],
        "gate_val_500k_bpb": overall["val_500k_bpb"],
        "winning_label": overall["label"],
    }
    (gate_dir / "winner.json").write_text(json.dumps(winner, indent=2))

    # Print clean gate summary table
    all_rows = c1_res + c2_res[:-1] + [res_hyb]
    print("\n" + "=" * 102)
    print("v30 50m (13.06M tok) <= 16.00 MB ABLATION GATE SUMMARY (vs v29.1 16MB = 1.7335 / 1.7600)")
    print("=" * 102)
    print(f"{'Config':<40s} | {'Size':>6s} | {'Val-100K':>8s} | {'Val-500K':>8s} | {'T1-100K':>7s} | {'us/tok':>6s} | {'Train':>6s}")
    print("-" * 102)
    for r in all_rows:
        mark = " *" if r["key"] == overall["key"] else ""
        print(
            f"{r['label']:<40s} | {r['actual_mb']:5.2f}M | {r['val_100k_bpb']:8.4f} | "
            f"{r['val_500k_bpb']:8.4f} | {r['val_100k_top1']:6.2f}% | {r['decode_us_tok']:6.1f} | {r['train_sec']:5.1f}s{mark}"
        )
    print("=" * 102)
    print(f"  Saved winning recipe -> {gate_dir / 'winner.json'}: {winner}")


# =============================================================================
# 4. MODE: sweep_scaling (16 MB & 64 MB WALL #3 50m -> 250m -> 1g SLOPE CHECK)
# =============================================================================

V30_PRESETS = {
    # (preset, budget_mb, use_anchor) -> (n_layers, H, H_s2, anchor_mb) — all strictly <= budget_mb!
    ("1L", 16, False): (1, 1024, 800,  0.0),   # 15.51 MB
    ("2L", 16, False): (2, 768,  480,  0.0),   # 15.36 MB
    ("4L", 16, False): (4, 512,  304,  0.0),   # 15.58 MB
    ("1L", 16, True):  (1, 1024, 544,  2.0),   # 15.51 MB (13.51 + 2.0)
    ("2L", 16, True):  (2, 768,  352,  2.0),   # 15.36 MB (13.36 + 2.0)
    ("4L", 16, True):  (4, 512,  240,  2.0),   # 15.58 MB (13.58 + 2.0)
    ("1L", 64, False): (1, 3840, 3584, 0.0),   # 61.51 MB
    ("2L", 64, False): (2, 2560, 2048, 0.0),   # 61.72 MB
    ("4L", 64, False): (4, 1536, 1280, 0.0),   # 61.87 MB
    ("1L", 64, True):  (1, 3584, 3072, 6.0),   # 61.30 MB
    ("2L", 64, True):  (2, 2560, 1664, 6.0),   # 61.72 MB
    ("4L", 64, True):  (4, 1536, 1088, 6.0),   # 61.87 MB
}


def run_sweep_scaling(
    scales: list[str],
    budgets_mb: list[int],
    data_dir: Path,
    out_dir: Path,
    arch: str = "native",
    preset: str = "auto",
    local_mode: int = -1,
    n_mem_heads: int = -1,
    delta_mode: int = -1,
    use_anchor: int = -1,
    model_tag: str = "tsetlin_v30",
    epochs_50m: int = 3,
    eval_every_shards: int = 16,
    save_ckpt_scales: set[str] | None = None,
    save_ckpt_budgets: set[int] | None = None,
) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    if save_ckpt_scales is None:
        save_ckpt_scales = {"1g"}
    if save_ckpt_budgets is None:
        save_ckpt_budgets = {64}
    saved_ckpts: list[Path] = []

    winner_path = out_dir / "v30_gate_50m" / "winner.json"
    if preset == "auto":
        if winner_path.exists():
            w = json.loads(winner_path.read_text())
            preset = w["preset"]
            if local_mode < 0: local_mode = int(w["local_mode"])
            if n_mem_heads < 0: n_mem_heads = int(w["n_mem_heads"])
            if delta_mode < 0: delta_mode = int(w["delta_mode"])
            if use_anchor < 0: use_anchor = 1 if w["use_anchor_10pct"] else 0
            print(f"  [Auto-Preset] Loaded Gate Winner from {winner_path}: {w}")
        else:
            preset = "2L"
            if local_mode < 0: local_mode = 2
            if n_mem_heads < 0: n_mem_heads = 16
            if delta_mode < 0: delta_mode = 2
            if use_anchor < 0: use_anchor = 0
            print(f"  [Default-Preset] No winner.json found; using {preset} simul_joint + 16H Hybrid-Delta (100% comp).")
    else:
        if local_mode < 0: local_mode = 2
        if n_mem_heads < 0: n_mem_heads = 16
        if delta_mode < 0: delta_mode = 2
        if use_anchor < 0: use_anchor = 0

    print("=" * 82)
    print(
        f"[v30] MODE: sweep_scaling | tag={model_tag} | preset={preset} | lm={local_mode} | "
        f"mem={n_mem_heads}H(d={delta_mode}) | anchor10%={bool(use_anchor)} | "
        f"scales={scales} | budgets={budgets_mb} MB | eval_every={eval_every_shards}sh"
    )
    print("=" * 82)

    lib_cpu = load_v30_kernel()
    lib_cu = ensure_v30_cuda_so(arch=arch)
    env = load_v28_cached_env(data_dir)

    for bmb in budgets_mb:
        if (preset, bmb, bool(use_anchor)) not in V30_PRESETS:
            raise ValueError(f"Unsupported (preset={preset}, budget={bmb}, anchor={bool(use_anchor)})")
        L, H, Hs2, anc_mb = V30_PRESETS[(preset, bmb, bool(use_anchor))]
        cfg = {
            "preset": preset, "n_layers": L, "H": H, "H_s2": Hs2,
            "local_mode": local_mode, "n_mem_heads": n_mem_heads, "delta_mode": delta_mode,
        }
        xs, ys = [], []
        for sc in scales:
            out_file = out_dir / f"{model_tag}_{sc}_{bmb}mb.json"
            ckpt_path = (
                out_dir / "v30_ckpts" / f"{model_tag}_{sc}_{bmb}mb_int8.npz"
                if (sc in save_ckpt_scales and bmb in save_ckpt_budgets)
                else None
            )
            if out_file.exists() and (ckpt_path is None or ckpt_path.exists()):
                prev = json.loads(out_file.read_text())
                print(
                    f"  [Resume Skip] {out_file.name}: {prev['actual_mb']:.2f} MB | "
                    f"Val-100K={prev['val_100k_bpb']:.4f} (T1={prev['val_100k_top1']:.2f}%) | "
                    f"Val-500K={prev['val_500k_bpb']:.4f}",
                    flush=True,
                )
                xs.append(float(prev["train_tokens"]))
                ys.append(float(prev["val_500k_bpb"]))
                if ckpt_path is not None and ckpt_path.exists():
                    saved_ckpts.append(ckpt_path)
                continue

            print(f"\n  >>> [{model_tag} | {sc} | {bmb} MB | L={L} H={H} Hs2={Hs2} mem={n_mem_heads}H anchor={anc_mb}MB]", flush=True)
            anc = LeanLexicalAnchor(data_dir, sc, env, anchor_budget_mb=anc_mb, arch=arch) if anc_mb > 0 else None
            res = train_and_eval_v30_run(
                lib_cpu, lib_cu, env, data_dir, sc, cfg, anchor=anc, epochs_50m=epochs_50m,
                eval_every_shards=eval_every_shards, save_ckpt_path=ckpt_path,
            )
            res["model"] = model_tag
            res["budget_mb"] = int(bmb)
            out_file.write_text(json.dumps(res, indent=2))
            if ckpt_path is not None and ckpt_path.exists():
                saved_ckpts.append(ckpt_path)
            print(
                f"  [{model_tag} {sc} | {res['actual_mb']:5.2f}/{bmb} MB] "
                f"Val-100KB BPB={res['val_100k_bpb']:.4f} (nat96={res['val_100k_nat96_bpb']:.4f}, "
                f"Cls {res['val_100k_cls_bpb']:.4f}+Wrd {res['val_100k_wrd_bpb']:.4f}, T1={res['val_100k_top1']:.2f}%) | "
                f"Val-500KB BPB={res['val_500k_bpb']:.4f} (T1={res['val_500k_top1']:.2f}%) | "
                f"{res['decode_us_tok']:.1f} us/tok | tr={res['train_sec']:.1f}s",
                flush=True,
            )
            xs.append(float(res["train_tokens"]))
            ys.append(float(res["val_500k_bpb"]))

        if len(xs) >= 2:
            slope, _ = np.polyfit(np.log(np.asarray(xs)), np.log(np.asarray(ys)), 1)
            alpha = float(-slope)
            delta = ys[-1] - ys[0]
            print(f"\n  ==> [{model_tag} @ {bmb} MB] Empirical Scaling Slope: alpha = {alpha:+.4f} | Delta BPB = {delta:+.4f}\n", flush=True)

    return saved_ckpts


# =============================================================================
# 5. PURE-INTEGER BIT-EXACT STREAMING GENERATOR & LIVE ROLLOUT AUDIT (JOB 3)
# =============================================================================

_V30_DECAY_MODES = (0, 1, 2, 1, 3, 3, 2, 2, 2, 2, 3, 3, 4, 4, 3, 3)
_V30_BETA_SH     = (1, 1, 1, 2, 2, 1, 2, 2, 1, 2, 1, 2, 2, 1, 2, 2)
_V30_IS_SPEC     = (False, True, True, False, False, True, False, False, True, True, True, False, False, True, False, False)
_V30_SH32        = np.arange(32, dtype=np.uint32)
_V30_SH16        = np.arange(16, dtype=np.uint16)


def _shr_trunc_i32(x: np.ndarray, sh: int) -> np.ndarray:
    if sh <= 0:
        return x.astype(np.int32, copy=False)
    x32 = x.astype(np.int32, copy=False)
    mask = np.int32((1 << sh) - 1)
    return ((x32 + ((x32 >> np.int32(31)) & mask)) >> np.int32(sh)).astype(np.int32, copy=False)


def _shr_trunc_scalar(x: int, sh: int) -> int:
    if sh <= 0:
        return int(x)
    x = int(x)
    return int(x / (1 << sh)) if x >= 0 else -int((-x) >> sh)


def _shr4_round_i32(x: np.ndarray) -> np.ndarray:
    x32 = x.astype(np.int32, copy=False)
    return ((x32 + np.int32(8) + (x32 >> np.int32(31))) >> np.int32(4)).astype(np.int32, copy=False)


def _int_tanh_q8_i32(ur: np.ndarray) -> np.ndarray:
    ur32 = ur.astype(np.int32, copy=False)
    neg = ur32 < 0
    ax = np.where(neg, -ur32, ur32)
    y = np.where(
        ax <= 128, ax - (ax >> 4),
        np.where(
            ax <= 256, 120 + (((ax - 128) * 5) >> 3),
            np.where(
                ax <= 512, 200 + (((ax - 256) * 3) >> 4),
                np.where(ax <= 768, 248 + ((ax - 512) >> 5), 256),
            ),
        ),
    ).astype(np.int32)
    return np.where(neg, -y, y).astype(np.int32)


def _rotl32(x: int, r: int) -> int:
    return ((x << r) | (x >> (32 - r))) & 0xFFFFFFFF


def _v30_int_boltzmann_q16(scores: np.ndarray, exp_lut: np.ndarray) -> np.ndarray:
    """Bit-exact match to C99 `v30_int_boltzmann_q16` (ZERO floats)."""
    smax = int(scores.max())
    lmax = len(exp_lut) - 1
    gaps = np.minimum(smax - scores.astype(np.int64), lmax).astype(np.int32)
    q = exp_lut[gaps].astype(np.uint64)
    tot = int(q.sum())
    if tot == 0:
        tot = 1
    return ((q << np.uint64(16)) // np.uint64(tot)).astype(np.int32)


class V30PureIntGenerator:
    """
    100% Pure-Integer, Zero-Float Streaming Autoregressive Decoder for `v30` int8 checkpoints.
    Bit-for-bit identical (`max_abs_diff == 0`) to `eval_v30_int8_stream_c` & `v30_cuda_eval_int8_stream`.
    """

    def __init__(self, q: dict[str, np.ndarray], meta: dict[str, Any], env: dict[str, Any]):
        self.meta = dict(meta)
        self.N_in = int(meta["N_in"])
        self.K_in = int(meta["K_in"])
        self.V_cls = int(meta["V_cls"])
        self.V_wrd = int(meta["V_wrd"])
        self.n_layers = int(meta["n_layers"])
        self.H = int(meta["H"])
        self.H_s2 = int(meta["H_s2"])
        self.Hz = self.H // 4
        self.n_banks = self.H // 64
        self.s2_off = self.H - self.H_s2
        self.use_tok_emb = int(meta["use_tok_emb"])
        self.n_mem_heads = int(meta["n_mem_heads"])
        self.delta_mode = int(meta["delta_overwrite"])

        self.in_u_sh = int(meta["in_u_sh"])
        self.in_g_rsh = int(meta["in_g_rsh"])
        self.rec_u_rsh = int(meta["rec_u_rsh"])
        self.rec_g_rsh = int(meta["rec_g_rsh"])
        self.up_u_rsh = int(meta["up_u_rsh"])
        self.up_g_rsh = int(meta["up_g_rsh"])
        self.out_cls_rsh = int(meta["out_cls_rsh"])
        self.out_wrd_rsh = int(meta["out_wrd_rsh"])
        self.ternary_mode = int(meta.get("ternary_mode", 0))
        self.density_shift = int(meta.get("density_shift", 2))
        if self.ternary_mode == 1 and "T_thr" in q:
            self.T_thr = q["T_thr"].reshape(self.n_layers, self.H).astype(np.int32)
        else:
            self.T_thr = None

        # Quantized int8 weights & shifted int32 biases
        self.Wuin8 = q["Wuin8"].reshape(self.N_in, self.H)
        self.Wgin8 = q["Wgin8"].reshape(self.N_in, 4)
        self.Wtoku8 = q["Wtoku8"].reshape(self.V_wrd, self.H) if self.use_tok_emb else None
        self.Wtokg8 = q["Wtokg8"].reshape(self.V_wrd, 4) if self.use_tok_emb else None
        self.Wup8 = q["Wup8"].reshape(self.n_layers - 1, self.H, self.H) if self.n_layers > 1 else None
        self.Wgup8 = q["Wgup8"].reshape(self.n_layers - 1, self.H, 4) if self.n_layers > 1 else None
        self.Wurec8 = q["Wurec8"].reshape(self.n_layers, self.n_banks, 64, 64)
        self.Wgrec8 = q["Wgrec8"].reshape(self.n_layers, 4, self.Hz)
        self.bu_e = q["bu_e"].reshape(self.n_layers, self.H).astype(np.int32)
        self.bg_e = q["bg_e"].reshape(self.n_layers, 4).astype(np.int32)
        self.Wocls8 = q["Wocls8"].reshape(self.n_layers, self.H, 256)
        self.Wowrd8 = q["Wowrd8"].reshape(self.n_layers, self.H_s2, self.V_wrd) if self.H_s2 > 0 else None
        self.bc_e = q["bc_e"].reshape(256).astype(np.int32)
        self.bw_e = q["bw_e"].reshape(self.V_wrd).astype(np.int32)
        self.Wmc8 = q["Wmc8"].reshape(16).astype(np.int32)
        self.Wmw8 = q["Wmw8"].reshape(16).astype(np.int32)

        # Shared structural & memory codebook tables
        self.feat_table = env["feat_table"]
        self.cls_tok = env["cls_tok"]
        self.cls_off = env["cls_off"]
        self.cls_members = env["cls_members"]
        self.exp_lut = env["exp_lut"]
        tk_k, ck_k, tv_u, cv_u, wv_u = env["mem_codes"]
        self.tok_key_u32 = tk_k
        self.cls_key_u32 = ck_k
        self.tok_val_u32 = tv_u
        # Precompute pure-integer {-1, +1} sign matrices for exact 16-bit bipolar dot-products
        self.cls_sign = np.where(((cv_u[:, :, None] >> _V30_SH16[None, None, :]) & 1) != 0, 1, -1).astype(np.int32)
        self.wrd_sign = np.where(((wv_u[:, :, None] >> _V30_SH16[None, None, :]) & 1) != 0, 1, -1).astype(np.int32)
        self.reset()

    @classmethod
    def from_ckpt(cls, ckpt_path: Path, env: dict[str, Any]) -> "V30PureIntGenerator":
        z = np.load(ckpt_path, allow_pickle=False)
        meta = json.loads(str(z["meta_json"]))
        q = {k: np.ascontiguousarray(z[k]) for k in z.files if k != "meta_json"}
        return cls(q, meta, env)

    def reset(self) -> None:
        self.m = np.zeros((self.n_layers, self.H), dtype=np.int32)
        self.s = np.zeros((self.n_layers, self.H), dtype=np.int8)
        self.S_mem = np.zeros((max(1, self.n_mem_heads), 32, 32), dtype=np.int16)
        self.rec_act = 0
        self.x_t2 = 0
        self.x_t3 = 0
        self.last_x = 0
        self.last_mem_keys = [0] * self.n_mem_heads
        self.last_r_mem = np.zeros((max(1, self.n_mem_heads), 32), dtype=np.int8)
        self.last_r_act = [0] * self.n_mem_heads

    def _build_head_key(self, h: int, k1: int, k2: int, k3: int, kc1: int, kc2: int) -> int:
        if h == 0 or h == 4 or h == 12:
            return k1
        if h == 1:
            return k1 ^ _rotl32(k2, 7)
        if h == 2:
            return k1 ^ _rotl32(k2, 7) ^ _rotl32(k3, 15)
        if h == 5:
            return k1 ^ _rotl32(k2, 11)
        if h == 6:
            return kc1 ^ _rotl32(kc2, 9)
        if h == 8:
            return k1 ^ _rotl32(k3, 13)
        if h == 9:
            return k2 ^ _rotl32(k3, 17)
        if h == 10:
            return k1 ^ _rotl32(kc2, 5)
        if h == 13:
            return k1 ^ _rotl32(k2, 19)
        src = self.s[0]
        if h == 3:
            off = 0
        elif h == 7:
            off = (self.H // 4) if self.H >= 128 else 32
        elif h == 11:
            off = (self.H // 2) if self.H >= 192 else 64
        elif h == 14:
            off = ((self.H * 3) // 4) if self.H >= 256 else 96
        else:
            if self.n_layers >= 2:
                src = self.s[self.n_layers - 1]
                off = 0
            else:
                off = (self.H - 32) if self.H >= 256 else 0
        sl = src[off : off + 32]
        bits = int(np.sum((sl >= 0).astype(np.uint32) << _V30_SH32))
        return bits

    def forward_step(self, x_tok: int) -> np.ndarray:
        """Advance recurrent latches & fast-weight read by 1 token; return exact Stage-1 logits[256]."""
        x_tok = int(x_tok)
        self.last_x = x_tok
        ft = self.feat_table[x_tok]
        act_in = ft[(ft != 0xFFFF) & (ft < self.N_in)].astype(np.int64)
        sc_c = self.bc_e.copy()

        for l in range(self.n_layers):
            s_prev = self.s[l].copy()
            if self.rec_act:
                sp_z = s_prev.reshape(4, self.Hz).astype(np.int32)
                g_rec_sum = (sp_z * self.Wgrec8[l].astype(np.int32)).sum(axis=1)
                sp_g = s_prev.reshape(self.n_banks, 64).astype(np.int32)
                u_rec_sum = np.einsum("gp,gpk->gk", sp_g, self.Wurec8[l].astype(np.int32)).reshape(self.H)
            else:
                g_rec_sum = np.zeros(4, dtype=np.int32)
                u_rec_sum = np.zeros(self.H, dtype=np.int32)

            if l == 0:
                if len(act_in) > 0:
                    in_u = self.Wuin8[act_in].astype(np.int32).sum(axis=0)
                    in_g = self.Wgin8[act_in].astype(np.int32).sum(axis=0)
                else:
                    in_u = np.zeros(self.H, dtype=np.int32)
                    in_g = np.zeros(4, dtype=np.int32)
                if self.use_tok_emb:
                    in_u += (self.Wtoku8[x_tok].astype(np.int32) << np.int32(1))
                    in_g += self.Wtokg8[x_tok].astype(np.int32)
                ig = _shr_trunc_i32(in_g, self.in_g_rsh) if self.in_g_rsh > 0 else in_g
                iu = (in_u << np.int32(self.in_u_sh)) if self.in_u_sh >= 0 else _shr_trunc_i32(in_u, -self.in_u_sh)
            else:
                sp_lo = self.s[l - 1]
                nz = np.flatnonzero(sp_lo)
                if len(nz) > 0:
                    sv = sp_lo[nz].astype(np.int32)
                    in_u = sv @ self.Wup8[l - 1, nz].astype(np.int32)
                    in_g = sv @ self.Wgup8[l - 1, nz].astype(np.int32)
                else:
                    in_u = np.zeros(self.H, dtype=np.int32)
                    in_g = np.zeros(4, dtype=np.int32)
                ig = _shr_trunc_i32(in_g, self.up_g_rsh)
                iu = _shr_trunc_i32(in_u, self.up_u_rsh)

            ar = self.bg_e[l] + _shr_trunc_i32(g_rec_sum, self.rec_g_rsh) + ig
            al = np.clip((ar + np.int32(64)) >> np.int32(3), 0, 16).astype(np.int32)
            ru = _shr_trunc_i32(u_rec_sum, self.rec_u_rsh) if self.rec_u_rsh > 0 else (u_rec_sum << np.int32(-self.rec_u_rsh))
            u = _int_tanh_q8_i32(self.bu_e[l] + ru + iu)
            al_h = np.repeat(al, self.Hz)
            mn = _shr4_round_i32(al_h * self.m[l] + (np.int32(16) - al_h) * u)
            if self.ternary_mode == 1 and self.T_thr is not None:
                ti = self.T_thr[l]
                sj = np.where(mn > ti, 1, np.where(mn < -ti, -1, 0)).astype(np.int8)
            else:
                sj = np.clip(_shr_trunc_i32(mn, 5), -7, 7).astype(np.int8)
            self.m[l] = mn
            self.s[l] = sj

            nz_s = np.flatnonzero(sj)
            if len(nz_s) > 0:
                l_sc = sj[nz_s].astype(np.int32) @ self.Wocls8[l, nz_s].astype(np.int32)
                sc_c += _shr_trunc_i32(l_sc, self.out_cls_rsh) if self.out_cls_rsh > 0 else l_sc

        if self.n_mem_heads > 0:
            k1 = int(self.tok_key_u32[x_tok])
            k2 = int(self.tok_key_u32[self.x_t2])
            k3 = int(self.tok_key_u32[self.x_t3])
            kc1 = int(self.cls_key_u32[int(self.cls_tok[x_tok])])
            kc2 = int(self.cls_key_u32[int(self.cls_tok[self.x_t2])])
            for h in range(self.n_mem_heads):
                ku = self._build_head_key(h, k1, k2, k3, kc1, kc2)
                self.last_mem_keys[h] = ku
                k_sign = np.where(((np.uint32(ku) >> _V30_SH32) & np.uint32(1)) != 0, 1, -1).astype(np.int32)
                acc = self.S_mem[h].astype(np.int32) @ k_sign
                rq = np.clip(_shr_trunc_i32(_shr_trunc_i32(acc, 5), 5), -7, 7).astype(np.int8)
                self.last_r_mem[h] = rq
                act = (1 if np.any(rq[:16] != 0) else 0) | (2 if np.any(rq[16:] != 0) else 0)
                self.last_r_act[h] = act
                wmh = int(self.Wmc8[h])
                if (act & 2) and wmh != 0:
                    cb = h & 3
                    sc = self.cls_sign[cb] @ rq[16:].astype(np.int32)
                    sc_c += _shr_trunc_i32(wmh * sc, 4)

        self.rec_act = 1
        return sc_c

    def score_class_words(self, c: int) -> np.ndarray:
        """Compute exact Stage-2 logits[Mc] for concept class c at the current timestep."""
        coff = int(self.cls_off[c])
        Mc = int(self.cls_off[c + 1]) - coff
        if Mc <= 1:
            return np.zeros(1, dtype=np.int32)
        sc_w = self.bw_e[coff : coff + Mc].copy()
        if self.H_s2 > 0:
            for l in range(self.n_layers):
                s2 = self.s[l, self.s2_off :]
                nz = np.flatnonzero(s2)
                if len(nz) > 0:
                    l_sw = s2[nz].astype(np.int32) @ self.Wowrd8[l, nz, coff : coff + Mc].astype(np.int32)
                    sc_w += _shr_trunc_i32(l_sw, self.out_wrd_rsh) if self.out_wrd_rsh > 0 else l_sw
        if self.n_mem_heads > 0:
            for h in range(self.n_mem_heads):
                wmh = int(self.Wmw8[h])
                if (self.last_r_act[h] & 1) and wmh != 0:
                    cb = h & 3
                    sc = self.wrd_sign[cb, coff : coff + Mc] @ self.last_r_mem[h, :16].astype(np.int32)
                    sc_w += _shr_trunc_i32(wmh * sc, 4)
        return sc_w

    def commit_next_token(self, y_tok: int) -> None:
        """Causally write observed/sampled y_tok into Bipolar-Delta Fast-Weight Memory and advance ring."""
        y_tok = int(y_tok)
        if self.n_mem_heads > 0:
            for h in range(self.n_mem_heads):
                ku = self.last_mem_keys[h]
                k_sign = np.where(((np.uint32(ku) >> _V30_SH32) & np.uint32(1)) != 0, 1, -1).astype(np.int32)
                val_u32 = int(self.tok_val_u32[h & 3, y_tok])
                target = np.where(((np.uint32(val_u32) >> _V30_SH32) & np.uint32(1)) != 0, 256, -256).astype(np.int32)
                dmode = _V30_DECAY_MODES[h]
                bsh = _V30_BETA_SH[h]
                v = self.S_mem[h].astype(np.int32)
                if dmode == 0:
                    dv = _shr4_round_i32(v * np.int32(15))
                elif dmode == 1:
                    dv = v - _shr_trunc_i32(v, 5)
                elif dmode == 2:
                    dv = v - _shr_trunc_i32(v, 6)
                elif dmode == 3:
                    dv = v - _shr_trunc_i32(v, 7)
                else:
                    dv = v - _shr_trunc_i32(v, 8)
                pred = _shr_trunc_i32(dv @ k_sign, 5)
                if self.delta_mode == 0:
                    d = _shr_trunc_i32(target, bsh + 1)
                elif self.delta_mode == 1:
                    d = _shr_trunc_i32(target - pred, bsh)
                else:
                    sub = _shr_trunc_i32(pred, 1) if _V30_IS_SPEC[h] else _shr_trunc_i32(pred, 2)
                    d = _shr_trunc_i32(target - sub, bsh + 1)
                nv = dv + d[:, None] * k_sign[None, :]
                self.S_mem[h] = np.clip(nv, -2048, 2048).astype(np.int16)
        self.x_t3 = self.x_t2
        self.x_t2 = self.last_x

    def generate(self, prompt_ids: np.ndarray, gen_len: int = 80, top_k: int = 1, seed: int = 42) -> list[int]:
        """Pure-integer streaming generation (top_k=1 greedy, top_k>1 exact hierarchical EXP_LUT Q16)."""
        self.reset()
        # Causal teacher-forced warm-up over prompt
        for t in range(1, len(prompt_ids)):
            self.forward_step(int(prompt_ids[t - 1]))
            self.commit_next_token(int(prompt_ids[t]))

        rng_state = (int(seed) * 0x9E3779B97F4A7C15 + 1) & 0xFFFFFFFFFFFFFFFF
        cur_x = int(prompt_ids[-1])
        out_ids: list[int] = []
        for _ in range(gen_len):
            sc_c = self.forward_step(cur_x)
            if top_k <= 1:
                c_star = int(np.argmax(sc_c))
                coff = int(self.cls_off[c_star])
                Mc = int(self.cls_off[c_star + 1]) - coff
                m_star = 0 if Mc <= 1 else int(np.argmax(self.score_class_words(c_star)))
                nxt = int(self.cls_members[coff + m_star])
            else:
                p_c = _v30_int_boltzmann_q16(sc_c, self.exp_lut)
                n_cand_c = min(256, max(8, top_k * 2))
                top_c = np.argpartition(-sc_c, n_cand_c - 1)[:n_cand_c]
                cand_toks: list[int] = []
                cand_prob: list[int] = []
                for c in top_c:
                    ci = int(c)
                    pc = int(p_c[ci])
                    if pc <= 0:
                        continue
                    coff = int(self.cls_off[ci])
                    Mc = int(self.cls_off[ci + 1]) - coff
                    if Mc <= 1:
                        cand_toks.append(int(self.cls_members[coff]))
                        cand_prob.append(pc * 65536)
                    else:
                        p_w = _v30_int_boltzmann_q16(self.score_class_words(ci), self.exp_lut)
                        for m in range(Mc):
                            pw = int(p_w[m])
                            if pw > 0:
                                cand_toks.append(int(self.cls_members[coff + m]))
                                cand_prob.append(pc * pw)
                if not cand_toks:
                    c_star = int(np.argmax(sc_c))
                    nxt = int(self.cls_members[int(self.cls_off[c_star])])
                else:
                    order = sorted(range(len(cand_prob)), key=lambda i: cand_prob[i], reverse=True)[:top_k]
                    tot_p = sum(cand_prob[i] for i in order)
                    # Pure-integer splitmix64 RNG draw (ZERO floats!)
                    rng_state = (rng_state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
                    z = rng_state
                    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
                    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
                    z = (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF
                    pick = z % max(1, tot_p)
                    acc = 0
                    nxt = cand_toks[order[0]]
                    for i in order:
                        acc += cand_prob[i]
                        if acc > pick:
                            nxt = cand_toks[i]
                            break
            self.commit_next_token(nxt)
            out_ids.append(nxt)
            cur_x = nxt
        return out_ids


def _extract_heldout_prompts(
    val_ids: np.ndarray, vocab: list[str], n_prompts: int = 15, prompt_len: int = 40
) -> list[np.ndarray]:
    """Extract evenly spaced held-out FineWeb-Edu prompts starting at clean newline/sentence boundaries."""
    N = len(val_ids)
    # Start after the Val-100KB prefix (~25k toks) when possible so prompts are fresh Val-500KB slices
    start_lo = min(26_000, max(0, N - n_prompts * (prompt_len + 100)))
    span = max(1, (N - prompt_len - 10) - start_lo)
    prompts: list[np.ndarray] = []
    for i in range(n_prompts):
        target = start_lo + int((i * span) // max(1, n_prompts))
        best = target
        for off in range(0, min(200, N - target - prompt_len - 2)):
            tok_s = vocab[int(val_ids[target + off])]
            if tok_s.endswith("\n") or tok_s.endswith(".") or tok_s.endswith("?"):
                best = target + off + 1
                break
        prompts.append(np.ascontiguousarray(val_ids[best : best + prompt_len], dtype=np.uint16))
    return prompts


def _score_rollout_metrics(
    prompt_ids: np.ndarray, gen_ids: list[int], vocab: list[str],
    cls_tok: np.ndarray, is_glue: np.ndarray,
) -> dict[str, Any]:
    gen_txt = "".join(vocab[t] for t in gen_ids)
    # 1. ParenBal: balanced () across continuation
    depth = 0
    paren_ok = True
    has_paren = False
    for ch in gen_txt:
        if ch == "(":
            depth += 1
            has_paren = True
        elif ch == ")":
            depth -= 1
            has_paren = True
            if depth < 0:
                paren_ok = False
    if depth != 0:
        paren_ok = False
    # 2. QuoteBal: even double-quote parity
    n_quotes = gen_txt.count('"')
    quote_ok = (n_quotes % 2 == 0)
    # 3. TopicRet: non-glue content token & concept-class overlap with prompt
    p_content = {int(t) for t in prompt_ids if int(is_glue[t]) == 0 and len(vocab[int(t)].strip()) >= 3}
    g_content = {int(t) for t in gen_ids if int(is_glue[t]) == 0 and len(vocab[int(t)].strip()) >= 3}
    p_cls = {int(cls_tok[t]) for t in p_content}
    g_cls = {int(cls_tok[t]) for t in g_content}
    topic_tok_hit = 1 if (p_content and len(p_content & g_content) >= 1) else 0
    topic_cls_hit = 1 if (len(p_cls & g_cls) >= min(2, len(p_cls)) and len(p_cls) > 0) else 0
    # 4. 4g-Loop: fraction of repeated 4-grams in gen_ids
    n4 = max(0, len(gen_ids) - 3)
    seen4: set[tuple[int, int, int, int]] = set()
    rep4 = 0
    for i in range(n4):
        g4 = (gen_ids[i], gen_ids[i + 1], gen_ids[i + 2], gen_ids[i + 3])
        if g4 in seen4:
            rep4 += 1
        else:
            seen4.add(g4)
    loop_rate = (rep4 / n4) if n4 > 0 else 0.0
    # 5. SentEnd: at least one sentence terminator
    sent_end = 1 if any(c in gen_txt for c in ".?!") else 0
    return {
        "paren_bal": int(paren_ok),
        "has_paren": int(has_paren),
        "quote_bal": int(quote_ok),
        "has_quote": int(n_quotes > 0),
        "topic_ret_tok": int(topic_tok_hit),
        "topic_ret_cls": int(topic_cls_hit),
        "loop_4g_rate": float(loop_rate),
        "zero_4g_loop": int(rep4 == 0),
        "sent_end": int(sent_end),
    }


def run_rollout_audit(
    ckpt_path: Path,
    data_dir: Path,
    out_dir: Path,
    n_prompts: int = 15,
    prompt_len: int = 40,
    gen_len: int = 80,
) -> dict[str, Any]:
    """Job 3: Pure-integer live 80-token rollout audit (Greedy + K=4) with structural metrics."""
    env = load_v28_cached_env(data_dir)
    gen = V30PureIntGenerator.from_ckpt(ckpt_path, env)
    vocab = env["vocab"]
    prompts = _extract_heldout_prompts(env["val_500k"], vocab, n_prompts=n_prompts, prompt_len=prompt_len)

    roll_dir = out_dir / "v30_rollouts"
    roll_dir.mkdir(parents=True, exist_ok=True)
    stem = ckpt_path.stem.replace("_int8", "")

    print("\n" + "=" * 86)
    print(f"[v30] MODE: rollout_audit | ckpt={ckpt_path.name} ({gen.meta.get('actual_mb', 0):.2f} MB) | {n_prompts} x {gen_len} toks")
    print("=" * 86, flush=True)

    summary: dict[str, Any] = {"ckpt": str(ckpt_path), "meta": gen.meta, "modes": {}}
    lines_txt: list[str] = [
        "=" * 86,
        f"v30 Live Rollout Audit: {ckpt_path.name} | {gen.meta}",
        "=" * 86,
    ]

    for mode_name, top_k in [("greedy", 1), ("top4", 4)]:
        t0 = time.perf_counter()
        recs: list[dict[str, Any]] = []
        agg = {k: 0.0 for k in ["paren_bal", "quote_bal", "topic_ret_tok", "topic_ret_cls", "loop_4g_rate", "zero_4g_loop", "sent_end"]}
        lines_txt.append(f"\n--- MODE: {mode_name.upper()} (top_k={top_k}, pure-integer zero-float) ---")
        for pi, p_ids in enumerate(prompts):
            g_ids = gen.generate(p_ids, gen_len=gen_len, top_k=top_k, seed=3100 + pi * 17 + top_k)
            p_txt = "".join(vocab[int(t)] for t in p_ids).replace("\n", "\\n")
            g_txt = "".join(vocab[int(t)] for t in g_ids).replace("\n", "\\n")
            m = _score_rollout_metrics(p_ids, g_ids, vocab, env["cls_tok"], env["is_glue"])
            for k in agg:
                agg[k] += m[k]
            recs.append({"idx": pi + 1, "prompt": p_txt, "gen": g_txt, "metrics": m})
            lines_txt.append(f"\n[{pi+1:02d}] PROMPT: {p_txt}")
            lines_txt.append(f"     GEN   : {g_txt}")
            lines_txt.append(
                f"     STATS : ParenBal={m['paren_bal']} QuoteBal={m['quote_bal']} "
                f"TopicRet(tok/cls)={m['topic_ret_tok']}/{m['topic_ret_cls']} "
                f"4g-Loop={m['loop_4g_rate']*100:.1f}% SentEnd={m['sent_end']}"
            )
        dt = time.perf_counter() - t0
        ms_tok = dt * 1000.0 / max(1, n_prompts * gen_len)
        msum = {k: round(v / max(1, n_prompts) * 100.0, 2) for k, v in agg.items()}
        msum["ms_per_tok_cpu"] = round(ms_tok, 2)
        summary["modes"][mode_name] = {"metrics_pct": msum, "rollouts": recs}
        print(
            f"  [{mode_name.upper():6s}] ParenBal={msum['paren_bal']:5.1f}% | QuoteBal={msum['quote_bal']:5.1f}% | "
            f"TopicRet(tok/cls)={msum['topic_ret_tok']:5.1f}%/{msum['topic_ret_cls']:5.1f}% | "
            f"4g-Loop={msum['loop_4g_rate']:5.1f}% (ZeroLoop={msum['zero_4g_loop']:5.1f}%) | "
            f"SentEnd={msum['sent_end']:5.1f}% | {ms_tok:.2f} ms/tok",
            flush=True,
        )
        # Print first 3 sample continuations cleanly in terminal output
        for rec in recs[:3]:
            print(f"    P{rec['idx']:02d}: {rec['prompt'][:110]}")
            print(f"      -> {rec['gen'][:180]}", flush=True)

    txt_path = roll_dir / f"rollouts_{stem}.txt"
    json_path = roll_dir / f"rollouts_{stem}.json"
    txt_path.write_text("\n".join(lines_txt) + "\n", encoding="utf-8")
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"  [Saved] Full {n_prompts}x2 rollouts -> {txt_path} & {json_path}", flush=True)
    return summary


# =============================================================================
# 6. MODE: overnight (JOB 1 + JOB 2 + JOB 3 + 6-WAY SCALING REPORT)
# =============================================================================

def run_overnight(data_dir: Path, out_dir: Path, arch: str = "native", eval_every_shards: int = 16) -> None:
    """
    Full unattended overnight Wall #3 suite (all auto-resuming, ZERO kernel changes):
      - Job 1: Official v30 2L-Joint Scaling Sweep (16 MB & 64 MB, 50m -> 250m -> 1g) + per-16-shard Val-100K curve
      - Job 2: 64 MB 4L-Joint (H=1536, Hs2=1280) Scaling Check (50m & 1g) + per-16-shard Val-100K curve
      - Job 3: Live 15x80-tok Rollout Audit (Greedy + Pure-Integer Top-4) on BOTH 1g 64 MB checkpoints
      - Job 4: Full Multi-Way Wall #3 Scaling Report (`v28_scaling_law_suite.py --mode report`)
    """
    t0 = time.time()
    print("=" * 86)
    print("[v30] MODE: overnight | Job 1 (2L-Joint 16/64MB) -> Job 2 (4L-Joint 64MB) -> Job 3 (Rollouts) -> Report")
    print("=" * 86, flush=True)

    # Job 1: Official v30 2L-Joint Scaling Sweep (16 MB & 64 MB, 50m -> 250m -> 1g)
    ckpts_2l = run_sweep_scaling(
        scales=["50m", "250m", "1g"], budgets_mb=[16, 64],
        data_dir=data_dir, out_dir=out_dir, arch=arch,
        preset="2L", local_mode=2, n_mem_heads=16, delta_mode=2, use_anchor=0,
        model_tag="tsetlin_v30", epochs_50m=3, eval_every_shards=eval_every_shards,
        save_ckpt_scales={"1g"}, save_ckpt_budgets={64},
    )

    # Job 2: 64 MB 4L-Joint (H=1536, Hs2=1280) on 50m & 1g
    ckpts_4l = run_sweep_scaling(
        scales=["50m", "1g"], budgets_mb=[64],
        data_dir=data_dir, out_dir=out_dir, arch=arch,
        preset="4L", local_mode=2, n_mem_heads=16, delta_mode=2, use_anchor=0,
        model_tag="tsetlin_v30_4L", epochs_50m=3, eval_every_shards=eval_every_shards,
        save_ckpt_scales={"1g"}, save_ckpt_budgets={64},
    )

    # Job 3: Live 15x80-tok Rollout Audits on both 1g 64 MB checkpoints
    for ck in ckpts_2l + ckpts_4l:
        if ck.exists():
            run_rollout_audit(ck, data_dir, out_dir, n_prompts=15, prompt_len=40, gen_len=80)

    # Job 4: Full Multi-Way Scaling Report + 1g Mid-Epoch Learning Curves
    print("\n" + "=" * 86)
    print("[v30] 1g 64 MB Per-16-Shard Val-100K Learning Curves (Checking Saturation vs. Still Dropping)")
    print("=" * 86)
    for tag in ["tsetlin_v30", "tsetlin_v30_4L"]:
        fp = out_dir / f"{tag}_1g_64mb.json"
        if fp.exists():
            d = json.loads(fp.read_text())
            curve = d.get("val_100k_curve", [])
            if curve:
                pts = " -> ".join(f"{c['toks_seen']/1e6:.0f}M:{c['val_100k_bpb']:.4f}" for c in curve)
                print(f"  {tag:16s} (64MB 1g): {pts}")

    from v28_scaling_law_suite import run_report
    print("")
    run_report(out_dir)
    print(f"\n[v30] Overnight suite completed in {(time.time() - t0)/3600.0:.2f} hours!", flush=True)



# =============================================================================
# 7. MODE: verify_v31 (BIT-EXACT CPU<->GPU PARITY FOR v31 TERNARY LATCHES)
# =============================================================================

def run_verify_v31(arch: str = "native") -> None:
    print("=" * 84)
    print("[v31] MODE: verify_v31 (Bit-Exact CPU<->GPU Parity: 48 Tensors + T_thr + Stats + Eval)")
    print("=" * 84)
    if torch.cuda.is_available():
        cc = torch.cuda.get_device_capability(0)
        props = torch.cuda.get_device_properties(0)
        print(f"  CUDA Device: sm_{cc[0]}{cc[1]} | {props.multi_processor_count} SMs | {props.total_memory / (1024**3):.2f} GiB VRAM")

    lib_cpu = load_v30_kernel()
    lib_cu = ensure_v30_cuda_so(arch=arch)

    rng = np.random.default_rng(3131)
    V = 512
    tok_to_cls = np.zeros(V, dtype=np.uint8)
    tok_to_loc = np.zeros(V, dtype=np.uint8)
    cls_sizes = np.zeros(256, dtype=np.uint16)
    for c in range(256):
        cls_sizes[c] = 1 if c < 24 else 2
    cls_sizes[255] = V - int(cls_sizes[:255].sum())
    cls_off = np.zeros(257, dtype=np.uint16)
    cls_off[1:] = np.cumsum(cls_sizes)
    cls_members = np.arange(V, dtype=np.uint16)
    for c in range(256):
        o0, o1 = int(cls_off[c]), int(cls_off[c + 1])
        for m, tok in enumerate(range(o0, o1)):
            tok_to_cls[tok] = c
            tok_to_loc[tok] = m
    feat_table = np.ascontiguousarray(rng.integers(0, 512, size=(V, 10), dtype=np.uint16))
    mem_codes = build_v30_delta_mem_codes(V, tok_to_cls, cls_members, seed=3132)
    exp_lut = np.ascontiguousarray(EXP_LUT_NP, dtype=np.int32)

    N_tok = 4096
    ids = np.ascontiguousarray(rng.integers(0, V, size=N_tok, dtype=np.uint16))
    chunk_off = np.arange(0, N_tok + 1, 128, dtype=np.int32)
    chunk_order = np.ascontiguousarray(rng.permutation(len(chunk_off) - 1), dtype=np.int32)
    w_off = np.zeros(N_tok + 1, dtype=np.uint64)
    w_off[1:] = np.cumsum(cls_sizes[tok_to_cls[ids]].astype(np.uint64))
    base_cls = np.ascontiguousarray(rng.integers(-200, 201, size=(N_tok, 256), dtype=np.int16))
    base_wrd = np.ascontiguousarray(rng.integers(-200, 201, size=int(w_off[-1]), dtype=np.int16))

    # One-time PTX JIT warm-up
    _mw = V30DeepCompositionalModule(
        lib_cpu, 512, 10, 256, V, 1, 256, 64, 1, 4, 2, seed=3100, ternary_mode=1, density_shift=2,
    )
    eval_v30_stream_gpu(lib_cu, _mw, ids[:16], feat_table, tok_to_cls, cls_off, w_off[:17], mem_codes=mem_codes)

    def _check(tag, L, H, Hs2, n_mem, dmode, lmode, al, use_base, tmode, dshift, co=chunk_off, cord=chunk_order, xids=ids, bc_n=8):
        m_c = V30DeepCompositionalModule(
            lib_cpu, 512, 10, 256, V, L, H, Hs2, 1, n_mem, dmode,
            seed=3150 + lmode * 11 + tmode * 3 + dshift,
            ternary_mode=tmode, density_shift=dshift, t_init=16, t_min=2, t_max=240,
        )
        m_g = V30DeepCompositionalModule(
            lib_cpu, 512, 10, 256, V, L, H, Hs2, 1, n_mem, dmode,
            seed=3150 + lmode * 11 + tmode * 3 + dshift,
            ternary_mode=tmode, density_shift=dshift, t_init=16, t_min=2, t_max=240,
        )
        bc = base_cls if use_base else None
        bw = base_wrd if use_base else None
        wo = w_off if use_base else None
        t0 = time.perf_counter()
        st_c = m_c.train_epoch_cpu(
            co, cord, xids, tok_to_cls, tok_to_loc, cls_off, wo, bc, bw,
            feat_table, exp_lut, mem_codes=mem_codes if n_mem > 0 else None,
            local_mode=lmode, active_layer=al, batch_chunks=bc_n,
            step_cls=20, step_wrd=20, step_w=16, step_g=12, step_tok=20, step_mem=16,
        )
        tc = (time.perf_counter() - t0) * 1000.0
        t1 = time.perf_counter()
        st_g = train_v30_epoch_gpu(
            lib_cu, m_g, co, cord, xids, tok_to_cls, tok_to_loc, cls_off, wo, bc, bw,
            feat_table, exp_lut, mem_codes=mem_codes if n_mem > 0 else None,
            local_mode=lmode, active_layer=al, batch_chunks=bc_n,
            step_cls=20, step_wrd=20, step_w=16, step_g=12, step_tok=20, step_mem=16,
        )
        tg = (time.perf_counter() - t1) * 1000.0

        diffs = []
        for k in m_c._weight_names:
            for grp, ac, ag in [
                (k, getattr(m_c, k), getattr(m_g, k)),
                (f"M.{k}", m_c.M[k], m_g.M[k]),
                (f"V.{k}", m_c.V[k], m_g.V[k]),
            ]:
                d = int(np.max(np.abs(ac.astype(np.int64) - ag.astype(np.int64))))
                if d > 0:
                    diffs.append((d, grp))
        td = int(np.max(np.abs(m_c.T_thr.astype(np.int64) - m_g.T_thr.astype(np.int64))))
        if td > 0:
            diffs.append((td, "T_thr"))
        sd = max(abs(int(st_c[k]) - int(st_g[k])) for k in ("total_fires", "latch_steps", "dead_latches", "sum_T"))
        if sd > 0:
            diffs.append((sd, "stats_out"))
        diffs.sort(reverse=True)
        max_d = diffs[0][0] if diffs else 0
        t_moved = int(np.count_nonzero(m_g.T_thr != 16))
        print(
            f"  {tag}: max_diff={max_d} (48+T+st) | dens={st_g['density_pct']:4.1f}% dead={st_g['dead_latches']} "
            f"meanT={st_g['mean_T']:4.1f} moved={t_moved}/{m_g.T_thr.size} | CPU={tc:.1f}ms GPU={tg:.1f}ms "
            f"[{'PASS' if max_d == 0 else 'FAIL'}]",
            flush=True,
        )
        assert max_d == 0, f"{tag} MISMATCH: {diffs[:8]} (st_c={st_c}, st_g={st_g})"
        return m_g, st_g

    _check("[1/7] v30 compat  (tm=0, L=2 H=256 Hs2=64  8H +base)", 2, 256, 64, 8, 2, 2, 0, True, 0, 2)
    m_eval, _ = _check("[2/7] v31 joint   (tm=1 s=2 25% L=3 H=256 Hs2=128 +b)", 3, 256, 128, 16, 2, 2, 0, True, 1, 2)
    assert np.any(m_eval.T_thr != 16), "Expected homeostasis to move T_thr in [2/7]"
    _check("[3/7] v31 casc    (tm=1 s=3 12% L=2 H=512 Hs2=128)   ", 2, 512, 128, 8, 1, 1, 0, False, 1, 3)
    m_gr, _ = _check("[4/7] v31 greedy  (tm=1 s=2 25% L=2 H=256 al=1)      ", 2, 256, 64, 16, 0, 0, 1, False, 1, 2)
    assert np.all(m_gr.T_thr[0] == 16), "Frozen layer 0 T_thr must stay unchanged in greedy_frz"
    assert np.any(m_gr.T_thr[1] != 16), "Active layer 1 T_thr must update in greedy_frz"

    co_odd = np.array([0, 31, 61, 90, 125, 162, 199], dtype=np.int32)
    ord_odd = np.array([5, 1, 3, 0, 4], dtype=np.int32)
    _check("[5/7] v31 oddKpad (tm=1 s=3 subset bc=3)             ", 2, 256, 64, 4, 2, 2, 0, False, 1, 3, co_odd, ord_odd, ids[:256], 3)

    reset_flags = np.zeros(N_tok, dtype=np.uint8)
    reset_flags[512] = 1
    reset_flags[1777] = 1
    reset_flags[1778] = 1
    reset_flags[3000] = 1
    oc_c, ow_c, _ = m_eval.eval_stream_int8_cpu(ids, feat_table, tok_to_cls, cls_off, w_off, reset_flags=reset_flags, mem_codes=mem_codes)
    oc_g, ow_g, _ = eval_v30_stream_gpu(lib_cu, m_eval, ids, feat_table, tok_to_cls, cls_off, w_off, reset_flags=reset_flags, mem_codes=mem_codes)
    cd = int(np.max(np.abs(oc_c.astype(np.int64) - oc_g.astype(np.int64))))
    wd = int(np.max(np.abs(ow_c.astype(np.int64) - ow_g.astype(np.int64))))
    print(f"  [6/7] v31 Eval Stream (multi-seg resets): cls_diff={cd}, wrd_diff={wd} [{'PASS' if (cd == 0 and wd == 0) else 'FAIL'}]", flush=True)
    assert cd == 0 and wd == 0

    # [7/7] V30PureIntGenerator parity + ternary_mode=2 GPU rc==-3 check
    q = m_eval.export_quantized_int8()
    meta = {
        "N_in": 512, "K_in": 10, "V_cls": 256, "V_wrd": V,
        "n_layers": m_eval.n_layers, "H": m_eval.H, "H_s2": m_eval.H_s2,
        "use_tok_emb": m_eval.use_tok_emb, "n_mem_heads": m_eval.n_mem_heads,
        "delta_overwrite": m_eval.delta_overwrite,
        "in_u_sh": m_eval.in_u_sh, "in_g_rsh": m_eval.in_g_rsh,
        "rec_u_rsh": m_eval.rec_u_rsh, "rec_g_rsh": m_eval.rec_g_rsh,
        "up_u_rsh": m_eval.up_u_rsh, "up_g_rsh": m_eval.up_g_rsh,
        "out_cls_rsh": m_eval.out_cls_rsh, "out_wrd_rsh": m_eval.out_wrd_rsh,
        "ternary_mode": m_eval.ternary_mode, "density_shift": m_eval.density_shift,
    }
    env_syn = {"feat_table": feat_table, "cls_tok": tok_to_cls, "cls_off": cls_off, "cls_members": cls_members, "exp_lut": exp_lut, "mem_codes": mem_codes}
    gen = V30PureIntGenerator(q, meta, env_syn)
    gen_cd = gen_wd = 0
    for t in range(1, 64):
        sc_c = gen.forward_step(int(ids[t - 1]))
        gen_cd = max(gen_cd, int(np.max(np.abs(sc_c - oc_c[t]))))
        yc = int(tok_to_cls[int(ids[t])])
        if int(cls_sizes[yc]) > 1:
            sc_w = gen.score_class_words(yc)
            o0, o1 = int(w_off[t]), int(w_off[t + 1])
            gen_wd = max(gen_wd, int(np.max(np.abs(sc_w - ow_c[o0:o1]))))
        gen.commit_next_token(int(ids[t]))
    m_kwta = V30DeepCompositionalModule(lib_cpu, 512, 10, 256, V, 1, 256, 64, 1, 0, 2, seed=3199, ternary_mode=2, density_shift=3)
    kwta_rejected = False
    try:
        train_v30_epoch_gpu(lib_cu, m_kwta, co_odd[:3], np.array([0, 1], dtype=np.int32), ids[:128], tok_to_cls, tok_to_loc, cls_off, None, None, None, feat_table, exp_lut, batch_chunks=2)
    except RuntimeError as e:
        kwta_rejected = ("rc=-3" in str(e))
    ok7 = (gen_cd == 0 and gen_wd == 0 and kwta_rejected)
    print(f"  [7/7] PureIntGen parity (cls={gen_cd}, wrd={gen_wd}) + GPU k-WTA rc=-3 ({kwta_rejected}) [{'PASS' if ok7 else 'FAIL'}]", flush=True)
    assert ok7
    print("  [ALL PASS] v31 ternary-latch CUDA trainer, evaluator & generator are 100.000% BIT-EXACT!\n")


# =============================================================================
# 8. MODE: gate_v31 (PHASE 2 FINEWEB-EDU GPU SLOPE GATE: 50m -> 250m, 16 MB)
# =============================================================================

def run_gate_v31(
    data_dir: Path,
    out_dir: Path,
    arch: str = "native",
    density_shifts: list[int] | None = None,
    t_init: int | None = None,
    t_min: int = 2,
    t_max: int = 248,
    shift_adj: int | None = None,
    epochs_50m: int = 3,
    wide_sparse: bool = False,
) -> None:
    if not density_shifts:
        density_shifts = [1, 2]
    gate_dir = out_dir / "v31_gate"
    gate_dir.mkdir(parents=True, exist_ok=True)

    # Load verified v30 16 MB 2L-Joint control (50m -> 250m) if present, else use exact archived values
    ctrl_50_100, ctrl_50_500 = 1.7731, 1.8023
    ctrl_250_100, ctrl_250_500 = 1.7583, 1.7883
    p50 = out_dir / "tsetlin_v30_50m_16mb.json"
    p250 = out_dir / "tsetlin_v30_250m_16mb.json"
    if p50.exists():
        d50 = json.loads(p50.read_text())
        ctrl_50_100, ctrl_50_500 = float(d50["val_100k_bpb"]), float(d50["val_500k_bpb"])
    if p250.exists():
        d250 = json.loads(p250.read_text())
        ctrl_250_100, ctrl_250_500 = float(d250["val_100k_bpb"]), float(d250["val_500k_bpb"])

    print("=" * 92)
    print(f"[v31] MODE: gate_v31 | Phase 2 FineWeb-Edu 16 MB 2L-Joint Slope Gate (50m -> 250m, skip 1g)")
    print(f"  density_shifts={density_shifts} | T_init={t_init} T=[{t_min},{t_max}] | shift_adj={shift_adj} | wide_sparse={wide_sparse}")
    print(f"  v30 Control (2L-Joint 15.36 MB): 50m={ctrl_50_100:.4f}/{ctrl_50_500:.4f} -> 250m={ctrl_250_100:.4f}/{ctrl_250_500:.4f} (d100={ctrl_250_100-ctrl_50_100:+.4f}, d500={ctrl_250_500-ctrl_50_500:+.4f})")
    print("=" * 92, flush=True)

    lib_cpu = load_v30_kernel()
    lib_cu = ensure_v30_cuda_so(arch=arch)
    env = load_v28_cached_env(data_dir)

    specs: list[tuple[str, str, int, dict[str, Any]]] = []
    for ds in density_shifts:
        pct_lbl = {1: "50", 2: "25", 3: "12p5", 4: "6p25", 5: "3p1"}[ds]
        tag = f"tsetlin_v31_d{pct_lbl}"
        lbl = f"v31-2L deadband {100.0/(1<<ds):.1f}% (s={ds}, H=768)"
        cfg = {
            "preset": "2L", "n_layers": 2, "H": 768, "H_s2": 480,
            "local_mode": 2, "n_mem_heads": 16, "delta_mode": 2,
            "ternary_mode": 1, "density_shift": ds,
            "t_init": t_init, "t_min": t_min, "t_max": t_max,
            "shift_adj": shift_adj,
        }
        specs.append((tag, lbl, 16, cfg))
    if wide_sparse:
        ds_w = density_shifts[-1]
        pct_lbl = {1: "50", 2: "25", 3: "12p5", 4: "6p25", 5: "3p1"}[ds_w]
        specs.append((
            f"tsetlin_v31_wide_d{pct_lbl}",
            f"v31-2L wide {100.0/(1<<ds_w):.1f}% (s={ds_w}, H=1536)",
            32,
            {
                "preset": "2L", "n_layers": 2, "H": 1536, "H_s2": 480,
                "local_mode": 2, "n_mem_heads": 16, "delta_mode": 2,
                "ternary_mode": 1, "density_shift": ds_w,
                "t_init": t_init, "t_min": t_min, "t_max": t_max,
                "shift_adj": shift_adj,
            },
        ))

    summary_rows = []
    for tag, lbl, bmb, cfg in specs:
        by_scale: dict[str, dict[str, Any]] = {}
        for sc in ("50m", "250m"):
            fp = gate_dir / f"{tag}_{sc}_{bmb}mb.json"
            if fp.exists():
                res = json.loads(fp.read_text())
                st = res.get("v31_stats", {})
                print(
                    f"  [Resume] {tag} {sc}: {res['actual_mb']:.2f} MB | Val-100K={res['val_100k_bpb']:.4f} "
                    f"Val-500K={res['val_500k_bpb']:.4f} | dens={st.get('final_shard_density_pct', 0):.1f}% "
                    f"dead={st.get('final_shard_dead_latches', 0)} meanT={st.get('mean_T', 0):.1f}",
                    flush=True,
                )
            else:
                print(f"\n  >>> [{tag} | {sc} | {lbl}]", flush=True)
                res = train_and_eval_v30_run(
                    lib_cpu, lib_cu, env, data_dir, sc, cfg,
                    epochs_50m=epochs_50m, eval_every_shards=0,
                )
                res["model"] = tag
                res["budget_mb"] = bmb
                res["label"] = lbl
                fp.write_text(json.dumps(res, indent=2))
                st = res.get("v31_stats", {})
                print(
                    f"  [Done]   {tag} {sc} | {res['actual_mb']:.2f} MB | "
                    f"Val-100K={res['val_100k_bpb']:.4f} (nat96={res['val_100k_nat96_bpb']:.4f}, "
                    f"Cls {res['val_100k_cls_bpb']:.4f}+Wrd {res['val_100k_wrd_bpb']:.4f}, T1={res['val_100k_top1']:.2f}%) | "
                    f"Val-500K={res['val_500k_bpb']:.4f} | dens={st.get('final_shard_density_pct', 0):.1f}% "
                    f"dead={st.get('final_shard_dead_latches', 0)}/{st.get('total_latches', 0)} "
                    f"meanT={st.get('mean_T', 0):.1f} [{st.get('min_T', 0)}..{st.get('max_T', 0)}] | tr={res['train_sec']:.1f}s",
                    flush=True,
                )
            by_scale[sc] = res
        r50, r250 = by_scale["50m"], by_scale["250m"]
        d100 = r250["val_100k_bpb"] - r50["val_100k_bpb"]
        d500 = r250["val_500k_bpb"] - r50["val_500k_bpb"]
        beat_50 = r50["val_100k_bpb"] < ctrl_50_100
        steep = d100 <= -0.035 or d500 <= -0.035
        verdict = "GO" if (beat_50 or steep) else "NO-GO"
        summary_rows.append((lbl, r50, r250, d100, d500, verdict))

    print("\n" + "=" * 116)
    print("v31 PHASE 2 FINEWEB-EDU GPU SLOPE GATE SUMMARY (50m -> 250m, 2L-Joint, 0 n-grams)")
    print("=" * 116)
    print(f"{'Config':<34s} | {'Size':>5s} | {'50m 100K/500K':>15s} | {'250m 100K/500K':>15s} | {'d100K':>7s} | {'d500K':>7s} | {'Dens':>5s} | {'Dead':>4s} | {'Verdict':>7s}")
    print("-" * 116)
    print(f"{'v30-2L int4 [-7,+7] (control)':<34s} | {'15.4M':>5s} | {ctrl_50_100:7.4f}/{ctrl_50_500:<7.4f} | {ctrl_250_100:7.4f}/{ctrl_250_500:<7.4f} | {ctrl_250_100-ctrl_50_100:+7.4f} | {ctrl_250_500-ctrl_50_500:+7.4f} | {'int4':>5s} | {'-':>4s} | {'CTRL':>7s}")
    for lbl, r50, r250, d100, d500, verdict in summary_rows:
        st = r250.get("v31_stats", {})
        print(
            f"{lbl:<34s} | {r250['actual_mb']:4.1f}M | {r50['val_100k_bpb']:7.4f}/{r50['val_500k_bpb']:<7.4f} | "
            f"{r250['val_100k_bpb']:7.4f}/{r250['val_500k_bpb']:<7.4f} | {d100:+7.4f} | {d500:+7.4f} | "
            f"{st.get('final_shard_density_pct', 0):4.1f}% | {st.get('final_shard_dead_latches', 0):4d} | {verdict:>7s}"
        )
    print("=" * 116)
    print("  Go criterion: beat v30 on 50m Val-100K (< %.4f) OR cut >= -0.035 BPB from 50m -> 250m." % ctrl_50_100, flush=True)



# =============================================================================
# 9. MODE: verify_v32 (BIT-EXACT CPU<->GPU PARITY FOR v32 PURE-INTEGER DFA)
# =============================================================================

def run_verify_v32(arch: str = "native") -> None:
    print("=" * 84)
    print("[v32] MODE: verify_v32 (Bit-Exact CPU<->GPU Parity for Pure-Integer DFA Modes 1..4)")
    print("=" * 84)
    lib_cpu = load_v30_kernel()
    lib_cu = ensure_v30_cuda_so(arch=arch)

    rng = np.random.default_rng(3232)
    V = 512
    tok_to_cls = np.zeros(V, dtype=np.uint8)
    tok_to_loc = np.zeros(V, dtype=np.uint8)
    cls_sizes = np.array([1 if c < 24 else 2 for c in range(256)], dtype=np.uint16)
    cls_sizes[255] = V - int(cls_sizes[:255].sum())
    cls_off = np.zeros(257, dtype=np.uint16)
    cls_off[1:] = np.cumsum(cls_sizes)
    cls_members = np.arange(V, dtype=np.uint16)
    for c in range(256):
        for m, tok in enumerate(range(int(cls_off[c]), int(cls_off[c + 1]))):
            tok_to_cls[tok] = c
            tok_to_loc[tok] = m
    feat_table = np.ascontiguousarray(rng.integers(0, 512, size=(V, 10), dtype=np.uint16))
    mem_codes = build_v30_delta_mem_codes(V, tok_to_cls, cls_members, seed=3233)
    exp_lut = np.ascontiguousarray(EXP_LUT_NP, dtype=np.int32)
    N_tok = 2048
    ids = np.ascontiguousarray(rng.integers(0, V, size=N_tok, dtype=np.uint16))
    chunk_off = np.arange(0, N_tok + 1, 128, dtype=np.int32)
    chunk_order = np.ascontiguousarray(rng.permutation(len(chunk_off) - 1), dtype=np.int32)
    w_off = np.zeros(N_tok + 1, dtype=np.uint64)
    w_off[1:] = np.cumsum(cls_sizes[tok_to_cls[ids]].astype(np.uint64))

    cases = [
        ("[1/5] v32 DFA-Replace (mode=1 tern s=3 L=4 H=256)", 4, 256, 64, 1, 3, "ternary", 0),
        ("[2/5] v32 DFA-Top     (mode=2 int8 s=8 L=4 H=256)", 4, 256, 64, 2, 8, "int8",    0),
        ("[3/5] v32 DFA-Add     (mode=3 tern s=4 L=3 H=256)", 3, 256, 64, 3, 4, "ternary", 0),
        ("[4/5] v32 DFA-All     (mode=4 tern s=3 L=3 H=256)", 3, 256, 64, 4, 3, "ternary", 0),
        ("[5/5] v32 DFA-Add+v31 (mode=3 tm=1 s=2 L=2 H=256)", 2, 256, 64, 3, 4, "ternary", 1),
    ]
    for tag, L, H, Hs2, dm, dr, dk, tm in cases:
        mc = V30DeepCompositionalModule(lib_cpu, 512, 10, 256, V, L, H, Hs2, 1, 16, 2, seed=3250 + dm,
                                        ternary_mode=tm, density_shift=2, dfa_mode=dm, dfa_rsh=dr, dfa_kind=dk)
        mg = V30DeepCompositionalModule(lib_cpu, 512, 10, 256, V, L, H, Hs2, 1, 16, 2, seed=3250 + dm,
                                        ternary_mode=tm, density_shift=2, dfa_mode=dm, dfa_rsh=dr, dfa_kind=dk)
        t0 = time.perf_counter()
        st_c = mc.train_epoch_cpu(chunk_off, chunk_order, ids, tok_to_cls, tok_to_loc, cls_off, None, None, None,
                                  feat_table, exp_lut, mem_codes=mem_codes, local_mode=2, batch_chunks=8,
                                  step_cls=20, step_wrd=20, step_w=16, step_g=12, step_tok=20, step_mem=16)
        tc = (time.perf_counter() - t0) * 1000.0
        t1 = time.perf_counter()
        st_g = train_v30_epoch_gpu(lib_cu, mg, chunk_off, chunk_order, ids, tok_to_cls, tok_to_loc, cls_off, None, None, None,
                                   feat_table, exp_lut, mem_codes=mem_codes, local_mode=2, batch_chunks=8,
                                   step_cls=20, step_wrd=20, step_w=16, step_g=12, step_tok=20, step_mem=16)
        tg = (time.perf_counter() - t1) * 1000.0
        diffs = []
        for k in mc._weight_names:
            for grp, ac, ag in [(k, getattr(mc, k), getattr(mg, k)), (f"M.{k}", mc.M[k], mg.M[k]), (f"V.{k}", mc.V[k], mg.V[k])]:
                d = int(np.max(np.abs(ac.astype(np.int64) - ag.astype(np.int64))))
                if d > 0:
                    diffs.append((d, grp))
        td = int(np.max(np.abs(mc.T_thr.astype(np.int64) - mg.T_thr.astype(np.int64))))
        if td > 0: diffs.append((td, "T_thr"))
        sd = max(abs(int(st_c[k]) - int(st_g[k])) for k in ("total_fires", "latch_steps", "dead_latches", "sum_T"))
        if sd > 0: diffs.append((sd, "stats_out"))
        if dm == 2:
            assert np.all(mg.W_out_cls[:-1] == 0) and np.all(mg.W_out_wrd[:-1] == 0), "DFA-Top intermediate heads must remain zero"
        max_d = max((x[0] for x in diffs), default=0)
        print(f"  {tag}: max_diff={max_d} (48+T+st) | CPU={tc:.1f}ms GPU={tg:.1f}ms [{'PASS' if max_d == 0 else 'FAIL'}]", flush=True)
        assert max_d == 0, f"{tag} MISMATCH: {diffs[:8]}"
    print("  [ALL PASS] v32 pure-integer DFA CUDA trainer is 100.000% BIT-EXACT with C99 CPU!\n")


def main() -> None:
    p = argparse.ArgumentParser(description="v30/v31/v32 Deep Local-Loss Compositional Tsetlin GPU Scaling Suite")
    p.add_argument("--mode", required=True, choices=["verify_v30", "verify_v31", "verify_v32", "gate_50m", "gate_v31", "sweep_scaling", "rollout_audit", "overnight"])
    p.add_argument("--scales", default="50m,250m,1g")
    p.add_argument("--budgets", default="16,64")
    p.add_argument("--preset", default="auto", choices=["auto", "1L", "2L", "4L"])
    p.add_argument("--local-mode", type=int, default=-1, help="0=greedy, 1=cascade, 2=joint (-1=auto)")
    p.add_argument("--mem-heads", type=int, default=-1, help="0, 4, 8, or 16 (-1=auto)")
    p.add_argument("--delta-mode", type=int, default=-1, help="0=Hebbian, 1=Hard-Delta, 2=Hybrid-Delta (-1=auto)")
    p.add_argument("--use-anchor", type=int, default=-1, help="0=100%% comp, 1=90/10 anchor (-1=auto)")
    p.add_argument("--tag", default="tsetlin_v30")
    p.add_argument("--epochs-50m", type=int, default=3)
    p.add_argument("--eval-every-shards", type=int, default=16, help="Print mid-epoch Val-100K BPB every N shards (0=off)")
    p.add_argument("--ckpt", default=None, help="Path to int8 .npz checkpoint for --mode rollout_audit")
    p.add_argument("--n-prompts", type=int, default=15)
    p.add_argument("--gen-len", type=int, default=80)
    p.add_argument("--data-dir", default="./v28_data")
    p.add_argument("--out-dir", default="./v28_results")
    p.add_argument("--density-shifts", default="1,2", help="Comma-separated v31 density_shift values for gate_v31 (1=50%%, 2=25%%, 3=12.5%%)")
    p.add_argument("--t-init", type=int, default=None, help="Initial T_thr (default: auto 128/192/216 for s=1/2/3)")
    p.add_argument("--t-min", type=int, default=2)
    p.add_argument("--t-max", type=int, default=248)
    p.add_argument("--shift-adj", type=int, default=None)
    p.add_argument("--wide-sparse", action="store_true", help="Also test 2x wider H=1536 sparse run in gate_v31")
    p.add_argument("--cuda-arch", default="native")
    args = p.parse_args()

    scales = [s.strip().lower() for s in args.scales.split(",") if s.strip()]
    budgets = [int(x.strip()) for x in args.budgets.split(",") if x.strip()]

    if args.mode == "verify_v30":
        run_verify_v30(arch=args.cuda_arch)
    elif args.mode == "verify_v31":
        run_verify_v31(arch=args.cuda_arch)
    elif args.mode == "verify_v32":
        run_verify_v32(arch=args.cuda_arch)
    elif args.mode == "gate_v31":
        dshifts = [int(x.strip()) for x in args.density_shifts.split(",") if x.strip()]
        run_gate_v31(
            Path(args.data_dir), Path(args.out_dir), arch=args.cuda_arch,
            density_shifts=dshifts, t_init=args.t_init, t_min=args.t_min, t_max=args.t_max,
            shift_adj=args.shift_adj, epochs_50m=args.epochs_50m, wide_sparse=args.wide_sparse,
        )
    elif args.mode == "gate_50m":
        run_gate_50m(Path(args.data_dir), Path(args.out_dir), arch=args.cuda_arch, epochs_50m=args.epochs_50m)
    elif args.mode == "sweep_scaling":
        run_sweep_scaling(
            scales, budgets, Path(args.data_dir), Path(args.out_dir),
            arch=args.cuda_arch, preset=args.preset, local_mode=args.local_mode,
            n_mem_heads=args.mem_heads, delta_mode=args.delta_mode,
            use_anchor=args.use_anchor, model_tag=args.tag, epochs_50m=args.epochs_50m,
            eval_every_shards=args.eval_every_shards,
        )
    elif args.mode == "rollout_audit":
        if not args.ckpt:
            raise ValueError("--ckpt path is required for --mode rollout_audit")
        run_rollout_audit(
            Path(args.ckpt), Path(args.data_dir), Path(args.out_dir),
            n_prompts=args.n_prompts, gen_len=args.gen_len,
        )
    elif args.mode == "overnight":
        run_overnight(
            Path(args.data_dir), Path(args.out_dir),
            arch=args.cuda_arch, eval_every_shards=args.eval_every_shards,
        )


if __name__ == "__main__":
    main()
