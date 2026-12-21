#!/usr/bin/env python3
"""
export_cardputer_v34.py

Exports a saved `v34` / `v34++` inference `.npz` checkpoint (from `tinystories_300k_bench.py`,
`wsp_v34_inspect.py`, or `cp1_chat_demo.py`) into a single self-contained `PIPX` `.bin` file
for Pip-Cardputer's `story.mod` (Pip Shell 0.9.5+, Module API 1.6, zero shell reflashing).

File layout (little-endian):
  [0..3]                "PIPX"
  [4..7]                uint32 header_len
  [8..8+header_len-1]   compact UTF-8 JSON starting with {"arch":"tsetlin_v34", ...}
                        (includes "vocab.offsets" so cardputer_sd.py `tiny` accepts it
                         with zero sidecar .vocab file and zero changes to cardputer_sd.py)
  [..data_start-1]      zero pad to 16-byte alignment
  [data_start..+255]    256-byte fixed little-endian "V34B" binary superblock + IEEE CRC32
  [data_start+256..]    16-byte aligned binary sections (vocab, BPE merges, LUTs, tree,
                        biases/gammas, packed int4/int8 weights & scales)

Pure Python standard library (zero third-party runtime dependencies; works on Python 3.9-3.14).
"""

from __future__ import annotations

import argparse
import ast
import ctypes
import json
import math
import os
import re
import struct
import subprocess
import sys
import tempfile
import zipfile
import zlib
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent

V34B_MAGIC = 0x42343356  # "V34B" little-endian
V34B_VERSION = 1
V34B_HDR_BYTES = 256
V34_LUT_HALF = 256
V34_SIG_HALF = 512
SIG_TAU = 64.0

TOKEN_RE = re.compile(r" ?[^\s]+|\n| +")
EOT_CHAR = "\x04"


# -------------------------------------------------------------------------
# 1. Pure-Stdlib .npy / .npz Reader & Writer (Zero NumPy Dependency)
# -------------------------------------------------------------------------

_NPY_STRUCT = {
    "|u1": ("B", 1), "<u1": ("B", 1),
    "|i1": ("b", 1), "<i1": ("b", 1),
    "<u2": ("<H", 2),
    "<i2": ("<h", 2),
    "<u4": ("<I", 4),
    "<i4": ("<i", 4),
    "<u8": ("<Q", 8),
    "<i8": ("<q", 8),
    "<f4": ("<f", 4),
    "<f8": ("<d", 8),
}


def read_npy_bytes(blob: bytes) -> tuple[str, tuple[int, ...], bytes]:
    if len(blob) < 10 or blob[:6] != b"\x93NUMPY":
        raise ValueError("Invalid .npy magic")
    major, minor = blob[6], blob[7]
    if major == 1:
        hlen = struct.unpack_from("<H", blob, 8)[0]
        h_off = 10
    elif major in (2, 3):
        hlen = struct.unpack_from("<I", blob, 8)[0]
        h_off = 12
    else:
        raise ValueError(f"Unsupported .npy version {major}.{minor}")
    hdr = ast.literal_eval(blob[h_off : h_off + hlen].decode("latin-1").strip())
    if hdr.get("fortran_order", False):
        raise ValueError("Fortran-order .npy arrays are not supported")
    descr = str(hdr["descr"])
    shape = tuple(int(x) for x in hdr["shape"])
    if descr not in _NPY_STRUCT:
        raise ValueError(f"Unsupported .npy dtype: {descr}")
    _, itemsize = _NPY_STRUCT[descr]
    n_elems = 1
    for d in shape:
        n_elems *= d
    data_off = h_off + hlen
    raw = blob[data_off : data_off + n_elems * itemsize]
    if len(raw) != n_elems * itemsize:
        raise ValueError(f"Truncated .npy payload: expected {n_elems * itemsize}, got {len(raw)}")
    return descr, shape, raw


def write_npy_bytes(descr: str, shape: tuple[int, ...], raw: bytes) -> bytes:
    header = f"{{'descr': {descr!r}, 'fortran_order': False, 'shape': {shape!r}, }}"
    hb = header.encode("latin-1")
    pad = (16 - ((10 + len(hb) + 1) % 16)) % 16
    hb = hb + (b" " * pad) + b"\n"
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(hb)) + hb + raw


def unpack_npy(blob: bytes) -> tuple[str, tuple[int, ...], list[Any]]:
    descr, shape, raw = read_npy_bytes(blob)
    fmt, itemsize = _NPY_STRUCT[descr]
    n = len(raw) // itemsize
    if n == 0:
        return descr, shape, []
    if fmt == "B":
        return descr, shape, list(raw)
    endian = fmt[0] if fmt[0] in ("<", ">") else ""
    code = fmt[-1]
    vals = list(struct.unpack(f"{endian}{n}{code}", raw))
    return descr, shape, vals


def load_npz_raw(path: Path) -> dict[str, tuple[str, tuple[int, ...], bytes]]:
    out: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
    with zipfile.ZipFile(path, "r") as zf:
        for name in zf.namelist():
            if not name.endswith(".npy"):
                continue
            key = name[:-4]
            out[key] = read_npy_bytes(zf.read(name))
    return out


def _as_list(entry: tuple[str, tuple[int, ...], bytes]) -> list[Any]:
    descr, _, raw = entry
    fmt, itemsize = _NPY_STRUCT[descr]
    n = len(raw) // itemsize
    if n == 0:
        return []
    if fmt == "B":
        return list(raw)
    endian = fmt[0] if fmt[0] in ("<", ">") else ""
    code = fmt[-1]
    return list(struct.unpack(f"{endian}{n}{code}", raw))


# -------------------------------------------------------------------------
# 2. Exact Bit-Identical Integer LUTs & WordBoundaryBPE Encoder
# -------------------------------------------------------------------------

def build_sig_q8_u8() -> bytes:
    """Q5 [-256..256] -> uint8 [1..255], bit-exact to tsetlin_lm_v34_hybrid.build_sig_q8_lut."""
    out = bytearray(2 * V34_LUT_HALF + 1)
    for idx in range(2 * V34_LUT_HALF + 1):
        x = (idx - V34_LUT_HALF) / 32.0
        p = 1.0 / (1.0 + math.exp(-x))
        v = int(round(p * 256.0))
        if v < 1:
            v = 1
        elif v > 255:
            v = 255
        out[idx] = v
    return bytes(out)


def build_tanh_q7_i8() -> bytes:
    """Q5 [-256..256] -> int8 [-127..127], bit-exact to tsetlin_lm_v34_hybrid.build_tanh_q7_lut."""
    vals: list[int] = []
    for idx in range(2 * V34_LUT_HALF + 1):
        x = (idx - V34_LUT_HALF) / 32.0
        v = int(round(math.tanh(x) * 127.0))
        if v < -127:
            v = -127
        elif v > 127:
            v = 127
        vals.append(v)
    return struct.pack(f"<{len(vals)}b", *vals)


def build_log_sig_q9_i16() -> bytes:
    """Q9 ln(sigmoid((i - 512) / 64)) for i = 0..1024, bit-exact to build_log_sig_lut_q9."""
    vals: list[int] = []
    for i in range(2 * V34_SIG_HALF + 1):
        x = (i - V34_SIG_HALF) / SIG_TAU
        # -log(1 + exp(-x))
        if x >= 0.0:
            ls = -math.log1p(math.exp(-x))
        else:
            ls = x - math.log1p(math.exp(x))
        v = int(round(ls * 512.0))
        if v < -32000:
            v = -32000
        elif v > 0:
            v = 0
        vals.append(v)
    return struct.pack(f"<{len(vals)}h", *vals)


def build_exp_q16_u16() -> bytes:
    """Q16 exp(-i / 128) * 65535 for i = 0..1024, bit-exact to build_exp_lut_q16."""
    vals: list[int] = []
    for i in range(1025):
        v = int(round(math.exp(-i / 128.0) * 65535.0))
        if v < 1:
            v = 1
        elif v > 65535:
            v = 65535
        vals.append(v)
    return struct.pack(f"<{len(vals)}H", *vals)


def normalize_ascii(text: str, lowercase: bool = False) -> str:
    s = "".join(ch if (32 <= ord(ch) < 127 or ch == "\n") else " " for ch in text)
    return s.lower() if lowercase else s


def bpe_encode_py(
    text: str,
    vocab: list[str],
    merges: list[tuple[int, int]],
    lowercase: bool = False,
) -> list[int]:
    base_len = len(vocab) - len(merges)
    char_to_id = {vocab[i]: i for i in range(base_len)}
    space_id = char_to_id.get(" ", 0)
    mrank = {p: i for i, p in enumerate(merges)}
    norm = normalize_ascii(text, lowercase=lowercase)
    out_all: list[int] = []
    for chunk in TOKEN_RE.findall(norm):
        if len(chunk) == 1 or chunk.isspace():
            out_all.extend(char_to_id.get(c, space_id) for c in chunk)
            continue
        syms = [char_to_id.get(c, space_id) for c in chunk]
        while len(syms) >= 2:
            best_r = 10**9
            best_p = None
            for i in range(len(syms) - 1):
                p = (syms[i], syms[i + 1])
                r = mrank.get(p)
                if r is not None and r < best_r:
                    best_r = r
                    best_p = p
            if best_p is None:
                break
            a, b = best_p
            new_id = base_len + best_r
            nxt: list[int] = []
            i = 0
            L = len(syms)
            while i < L:
                if i + 1 < L and syms[i] == a and syms[i + 1] == b:
                    nxt.append(new_id)
                    i += 2
                else:
                    nxt.append(syms[i])
                    i += 1
            syms = nxt
        out_all.extend(syms)
    return out_all


# -------------------------------------------------------------------------
# 3. Tree Decomposition (Exact Parity with split_tree_tiers + Parent Links)
# -------------------------------------------------------------------------

def build_tree_tables(
    V: int,
    n_nodes: int,
    child_l: list[int],
    child_r: list[int],
    coarse_cut: int,
) -> dict[str, Any]:
    depth = [-1] * n_nodes
    parent_dir = [0xFFFF] * n_nodes
    leaf_parent = [0xFFFF] * V

    stack: list[tuple[int, int]] = [(0, 0)]
    while stack:
        u, d = stack.pop()
        if u < 0 or u >= n_nodes:
            raise ValueError(f"Invalid internal node index {u}")
        if depth[u] != -1:
            raise ValueError(f"Cycle detected at tree node {u}")
        depth[u] = d
        cl = child_l[u]
        cr = child_r[u]
        if cl < 0:
            tok = -(cl + 1)
            if tok < 0 or tok >= V:
                raise ValueError(f"Invalid left leaf token {tok} at node {u}")
            leaf_parent[tok] = u  # bit 15 = 0 (left)
        else:
            parent_dir[cl] = u  # bit 15 = 0 (left)
            stack.append((cl, d + 1))
        if cr < 0:
            tok = -(cr + 1)
            if tok < 0 or tok >= V:
                raise ValueError(f"Invalid right leaf token {tok} at node {u}")
            leaf_parent[tok] = 0x8000 | u  # bit 15 = 1 (right)
        else:
            parent_dir[cr] = 0x8000 | u  # bit 15 = 1 (right)
            stack.append((cr, d + 1))

    if any(d < 0 for d in depth):
        raise ValueError("Unreachable internal node in SemFreq tree")
    if any(lp == 0xFFFF for lp in leaf_parent):
        raise ValueError("Missing leaf token in SemFreq tree")

    node_is_fine = [0] * n_nodes
    node_bidx = [0] * n_nodes
    c_idx = 0
    f_idx = 0
    for nd in range(n_nodes):
        if depth[nd] < coarse_cut:
            node_is_fine[nd] = 0
            node_bidx[nd] = c_idx
            c_idx += 1
        else:
            node_is_fine[nd] = 1
            node_bidx[nd] = f_idx
            f_idx += 1

    node_bidx_flag = [
        (0x8000 if node_is_fine[nd] else 0) | node_bidx[nd]
        for nd in range(n_nodes)
    ]
    return {
        "depth": depth,
        "n_coarse": c_idx,
        "n_fine": f_idx,
        "node_is_fine": node_is_fine,
        "node_bidx": node_bidx,
        "node_bidx_flag": node_bidx_flag,
        "parent_dir": parent_dir,
        "leaf_parent": leaf_parent,
    }


# -------------------------------------------------------------------------
# 4. Optional Golden Token Generation via Desktop Reference C Kernel
# -------------------------------------------------------------------------

def _compile_v34_ref_so() -> Path | None:
    c_src = ROOT / "tsetlin_v34_hybrid_kernel.c"
    if not c_src.exists():
        return None
    so_path = Path(tempfile.gettempdir()) / "libtsetlin_v34_export_ref.so"
    hdr = ROOT / "v28_scaling" / "v28_integer_math.h"
    need = not so_path.exists()
    if not need:
        sm = so_path.stat().st_mtime
        if c_src.stat().st_mtime > sm or (hdr.exists() and hdr.stat().st_mtime > sm):
            need = True
    if need:
        cc = os.environ.get("CC", "cc")
        cmd = [
            cc, "-O2", "-shared", "-fPIC", "-Wall", "-Wextra",
            f"-I{ROOT}", "-o", str(so_path), str(c_src),
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if res.returncode != 0:
            return None
    return so_path


def _generate_golden_c(
    z: dict[str, tuple[str, tuple[int, ...], bytes]],
    cfg_d: dict[str, int],
    tinfo: dict[str, Any],
    prompt_ids: list[int],
    gen_len: int,
) -> list[int] | None:
    so_path = _compile_v34_ref_so()
    if so_path is None:
        return None
    lib = ctypes.CDLL(str(so_path))

    c_i32 = ctypes.c_int32
    c_u64 = ctypes.c_uint64
    p_i8 = ctypes.POINTER(ctypes.c_int8)
    p_u8 = ctypes.POINTER(ctypes.c_uint8)
    p_i16 = ctypes.POINTER(ctypes.c_int16)
    p_u16 = ctypes.POINTER(ctypes.c_uint16)
    p_i32 = ctypes.POINTER(ctypes.c_int32)
    p_u64 = ctypes.POINTER(ctypes.c_uint64)

    class V34EvalView(ctypes.Structure):
        _fields_ = [
            ("V", c_i32), ("n_nodes", c_i32), ("MD", c_i32), ("n_coarse", c_i32), ("n_fine", c_i32),
            ("L", c_i32), ("H", c_i32), ("fine_l0", c_i32), ("D_c", c_i32), ("D_f", c_i32),
            ("in_rsh", c_i32), ("rsh_c", c_i32), ("rsh_f", c_i32),
            ("head_mask", c_i32), ("attn_win", c_i32), ("h2_win", c_i32),
            ("h3_win", c_i32), ("h3_scale", c_i32), ("h3_smooth_q8", c_i32),
            ("E_8", p_i8), ("Wz_8", p_i8), ("Wh_8", p_i8),
            ("bz_8", p_i32), ("bh_8", p_i32), ("gam_8", p_i8),
            ("Wc_8", p_i8), ("bc_8", p_i32), ("Wf_8", p_i8), ("bf_8", p_i32),
            ("wh_8", p_i32),
            ("node_is_fine", p_u8), ("node_bidx", p_i32), ("node_p1_q8", p_u8),
            ("path_len", p_u8), ("path_nodes", p_i32), ("path_bits", p_u8),
            ("child_l", p_i32), ("child_r", p_i32),
            ("tok_c64", p_u64), ("sig_q8", p_u16), ("tanh_q7", p_i8),
            ("w_bits", c_i32), ("head_bits", c_i32),
            ("use_shift", c_i32), ("spatial_bp", c_i32),
            ("E_4", p_u8), ("Es", p_u8),
            ("Wz_4", p_u8), ("Wzs", p_u8),
            ("Wh_4", p_u8), ("Whs", p_u8),
            ("Wc_4", p_u8), ("Wcs", p_u8),
            ("Wf_4", p_u8), ("Wfs", p_u8),
            ("use_resid", c_i32), ("wc_per_layer", c_i32),
            ("i4_cap_q6", c_i32),
        ]

    lib.v34_generate_batch_c.argtypes = [
        c_i32, p_u16, p_i32,
        c_i32, c_i32, c_i32, c_i32,
        ctypes.POINTER(V34EvalView), p_u16, p_i16, p_u16,
        c_u64, p_u16,
    ]
    lib.v34_generate_batch_c.restype = c_u64

    keepalive: list[Any] = []

    def _buf(raw: bytes, ct):
        b = ctypes.create_string_buffer(raw, len(raw))
        keepalive.append(b)
        return ctypes.cast(b, ctypes.POINTER(ct))

    def _arr_i32(vals: list[int]):
        return _buf(struct.pack(f"<{len(vals)}i", *vals), c_i32)

    def _arr_u8(vals: list[int]):
        return _buf(bytes(vals), ctypes.c_uint8)

    sig_u8 = build_sig_q8_u8()
    sig_u16_raw = struct.pack(f"<{len(sig_u8)}H", *sig_u8)
    tanh_raw = build_tanh_q7_i8()
    lsig_raw = build_log_sig_q9_i16()
    elut_raw = build_exp_q16_u16()
    sig_lut_vals = [
        max(1, min(65535, int(round(65536.0 / (1.0 + math.exp(-((i - 512) / SIG_TAU)))))))
        for i in range(1025)
    ]
    sig_lut_raw = struct.pack("<1025H", *sig_lut_vals)

    view = V34EvalView()
    view.V = cfg_d["V"]
    view.n_nodes = cfg_d["n_nodes"]
    view.MD = cfg_d["MD"]
    view.n_coarse = cfg_d["n_coarse"]
    view.n_fine = cfg_d["n_fine"]
    view.L = cfg_d["L"]
    view.H = cfg_d["H"]
    view.fine_l0 = cfg_d["fine_l0"]
    view.D_c = cfg_d["D_c"]
    view.D_f = cfg_d["D_f"]
    view.in_rsh = cfg_d["in_rsh"]
    view.rsh_c = cfg_d["rsh_c"]
    view.rsh_f = cfg_d["rsh_f"]
    view.head_mask = cfg_d["head_mask"]
    view.attn_win = 1024
    view.h2_win = 128
    view.h3_win = cfg_d["h3_win"]
    view.h3_scale = cfg_d["h3_scale"]
    view.h3_smooth_q8 = cfg_d["h3_smooth_q8"]
    view.w_bits = cfg_d["w_bits"]
    view.head_bits = cfg_d["head_bits"]
    view.use_shift = cfg_d["use_shift"]
    view.spatial_bp = 0
    view.use_resid = cfg_d["use_resid"]
    view.wc_per_layer = cfg_d["wc_per_layer"]
    view.i4_cap_q6 = 14280

    if cfg_d["w_bits"] == 4:
        view.E_4 = _buf(z["m_E_4"][2], ctypes.c_uint8)
        view.Es = _buf(z["m_Es"][2], ctypes.c_uint8)
        view.Wz_4 = _buf(z["m_Wz_4"][2], ctypes.c_uint8)
        view.Wzs = _buf(z["m_Wzs"][2], ctypes.c_uint8)
        view.Wh_4 = _buf(z["m_Wh_4"][2], ctypes.c_uint8)
        view.Whs = _buf(z["m_Whs"][2], ctypes.c_uint8)
    else:
        view.E_8 = _buf(z["m_E_8"][2], ctypes.c_int8)
        view.Wz_8 = _buf(z["m_Wz_8"][2], ctypes.c_int8)
        view.Wh_8 = _buf(z["m_Wh_8"][2], ctypes.c_int8)

    view.bz_8 = _arr_i32(_as_list(z["m_bz_8"]))
    view.bh_8 = _arr_i32(_as_list(z["m_bh_8"]))
    view.gam_8 = _buf(z["m_gm_8"][2], ctypes.c_int8)

    if cfg_d["head_bits"] == 4:
        view.Wc_4 = _buf(z["m_Wc_4"][2], ctypes.c_uint8)
        view.Wcs = _buf(z["m_Wcs"][2], ctypes.c_uint8)
        view.Wf_4 = _buf(z["m_Wf_4"][2], ctypes.c_uint8)
        view.Wfs = _buf(z["m_Wfs"][2], ctypes.c_uint8)
    else:
        view.Wc_8 = _buf(z["m_Wc_8"][2], ctypes.c_int8)
        view.Wf_8 = _buf(z["m_Wf_8"][2], ctypes.c_int8)

    view.bc_8 = _arr_i32(_as_list(z["m_bc_8"]))
    view.bf_8 = _arr_i32(_as_list(z["m_bf_8"]))
    view.wh_8 = _arr_i32(_as_list(z["m_wh_8"]))

    view.node_is_fine = _arr_u8(tinfo["node_is_fine"])
    view.node_bidx = _arr_i32(tinfo["node_bidx"])
    view.node_p1_q8 = _buf(z["m_node_p1_q8"][2], ctypes.c_uint8)
    view.path_len = _buf(z["path_len"][2], ctypes.c_uint8)
    view.path_nodes = _buf(z["path_nodes"][2], c_i32)
    view.path_bits = _buf(z["path_bits"][2], ctypes.c_uint8)
    view.child_l = _buf(z["child_l"][2], c_i32)
    view.child_r = _buf(z["child_r"][2], c_i32)
    view.tok_c64 = _buf(z["tok_c64"][2], c_u64)
    view.sig_q8 = _buf(sig_u16_raw, ctypes.c_uint16)
    view.tanh_q7 = _buf(tanh_raw, ctypes.c_int8)

    p_ids_arr = (ctypes.c_uint16 * len(prompt_ids))(*prompt_ids)
    p_off_arr = (c_i32 * 2)(0, len(prompt_ids))
    out_arr = (ctypes.c_uint16 * gen_len)()
    lib.v34_generate_batch_c(
        1, p_ids_arr, p_off_arr,
        gen_len, 1, 8, 0,
        ctypes.byref(view),
        _buf(sig_lut_raw, ctypes.c_uint16),
        _buf(lsig_raw, ctypes.c_int16),
        _buf(elut_raw, ctypes.c_uint16),
        3401, out_arr,
    )
    return [int(out_arr[i]) for i in range(gen_len)]


# -------------------------------------------------------------------------
# 5. Main PIPX tsetlin_v34 Exporter
# -------------------------------------------------------------------------

def _align16(n: int) -> int:
    return (n + 15) & ~15


def export_v34_to_pipx(
    ckpt_path: Path,
    out_path: Path,
    gen_head_mask: int = 8,
    h3_win: int = 1024,
    h3_scale: int = 64,
    h3_smooth_q8: int = 256,
    golden_prompt: str = "Once upon a time,",
    golden_len: int = 32,
    verify_c: bool = True,
) -> dict[str, Any]:
    z = load_npz_raw(ckpt_path)
    backend = z["backend"][2].decode("utf-8")
    if backend != "v34":
        raise ValueError(f"Expected backend='v34', got {backend!r}")
    meta = json.loads(z["meta_json"][2].decode("utf-8"))

    # Parse model cfg
    vals = _as_list(z["m_cfg"])
    V, L, H, F, cc, ckpt_hm, ir, rc, rf = [int(x) for x in vals[:9]]
    fl0 = int(vals[9]) if len(vals) >= 10 else (L - F)
    w_bits = int(vals[10]) if len(vals) >= 11 else 8
    head_bits = int(vals[11]) if len(vals) >= 12 else 8
    use_shift = int(vals[12]) if len(vals) >= 13 else 0
    use_resid = int(vals[14]) if len(vals) >= 15 else 0
    wc_per_layer = int(vals[15]) if len(vals) >= 16 else 0
    if head_bits == 8:
        wc_per_layer = 0

    if w_bits not in (4, 8):
        raise ValueError(f"Cardputer v34_eval supports w_bits=4 or 8 (got {w_bits}; t5/w2 is intentionally excluded for speed)")
    if head_bits not in (4, 8):
        raise ValueError(f"Cardputer v34_eval supports head_bits=4 or 8 (got {head_bits})")
    if not (1 <= L <= 8 and 16 <= H <= 512 and 1 <= F <= L and 0 <= fl0 <= L - F):
        raise ValueError(f"Unsupported dimensions L={L} H={H} F={F} fl0={fl0}")

    # Cardputer runtime supports H3-only (8) or backbone-only (0)
    eff_hm = gen_head_mask if gen_head_mask >= 0 else (8 if (ckpt_hm & 8) else 0)
    if eff_hm not in (0, 8):
        raise ValueError(f"Cardputer v34 supports gen_head_mask in {{0, 8}} (got {eff_hm})")
    if eff_hm == 8 and (ckpt_hm & 8) == 0:
        eff_hm = 0

    n_nodes = int(_as_list(z["tree_nn"])[0])
    MD = int(_as_list(z["tree_MD"])[0])
    if n_nodes != V - 1:
        raise ValueError(f"Expected n_nodes == V - 1 ({V - 1}), got {n_nodes}")
    if not (1 <= MD <= 24):
        raise ValueError(f"Unsupported tree depth MD={MD}")

    # Reconstruct vocabulary & BPE merges
    v_raw = z["v_raw"][2]
    v_offs = [int(x) for x in _as_list(z["v_offs"])]
    if len(v_offs) != V + 1:
        raise ValueError(f"Expected V+1={V + 1} vocab offsets, got {len(v_offs)}")
    vocab = [v_raw[v_offs[i] : v_offs[i + 1]].decode("utf-8") for i in range(V)]
    merges_flat = [int(x) for x in _as_list(z["merges"])]
    if len(merges_flat) % 2 != 0:
        raise ValueError("Corrupt merges array")
    merges = [(merges_flat[i], merges_flat[i + 1]) for i in range(0, len(merges_flat), 2)]
    n_merges = len(merges)
    n_base = V - n_merges
    if n_base < 1:
        raise ValueError(f"Invalid n_base={n_base}")

    nl_id = int(_as_list(z["nl_id"])[0]) if "nl_id" in z else -1
    if nl_id < 0 or nl_id >= V:
        nl_id = vocab.index("\n") if "\n" in vocab else 0xFFFFFFFF
    eot_id = int(_as_list(z["eot_id"])[0]) if "eot_id" in z else -1
    if eot_id < 0 or eot_id >= V:
        eot_id = vocab.index(EOT_CHAR) if EOT_CHAR in vocab else -1
    space_id = vocab.index(" ") if " " in vocab else 0
    lowercase = 1 if str(meta.get("case", "mixed")).lower() == "lower" else 0

    child_l = [int(x) for x in _as_list(z["child_l"])]
    child_r = [int(x) for x in _as_list(z["child_r"])]
    tinfo = build_tree_tables(V, n_nodes, child_l, child_r, cc)
    n_coarse = tinfo["n_coarse"]
    n_fine = tinfo["n_fine"]
    D_c = L * H
    D_f = F * H

    # Extract & range-check biases / gates / scales
    bz = [int(x) for x in _as_list(z["m_bz_8"])]
    bh = [int(x) for x in _as_list(z["m_bh_8"])]
    bc = [int(x) for x in _as_list(z["m_bc_8"])]
    bf_all = [int(x) for x in _as_list(z["m_bf_8"])]
    bf = bf_all[:n_fine]
    gm_raw = z["m_gm_8"][2]
    wh_all = [int(x) for x in _as_list(z["m_wh_8"])]
    if len(wh_all) != 5 * MD:
        raise ValueError(f"Expected wh_8 length {5 * MD}, got {len(wh_all)}")
    wh_h3 = wh_all[4 * MD : 5 * MD]
    node_p1_raw = z["m_node_p1_q8"][2]

    if len(bz) != L * H or len(bh) != L * H or len(gm_raw) != L * H:
        raise ValueError("Layer bias/gamma length mismatch")
    if len(bc) != n_coarse or len(bf) != n_fine:
        raise ValueError(f"Tree bias length mismatch: bc={len(bc)}/{n_coarse}, bf={len(bf)}/{n_fine}")
    if len(node_p1_raw) != n_nodes:
        raise ValueError("node_p1_q8 length mismatch")

    rb_e = (H + 1) // 2 if w_bits == 4 else H
    rb_w = (H + 1) // 2 if w_bits == 4 else H
    rb_c = (L * ((H + 1) // 2) if wc_per_layer else (D_c + 1) // 2) if head_bits == 4 else D_c
    rb_f = (F * ((H + 1) // 2) if wc_per_layer else (D_f + 1) // 2) if head_bits == 4 else D_f

    if w_bits == 4:
        emb_w = z["m_E_4"][2]
        emb_s = z["m_Es"][2]
        wz_w = z["m_Wz_4"][2]
        wz_s = z["m_Wzs"][2]
        wh_w = z["m_Wh_4"][2]
        wh_s = z["m_Whs"][2]
    else:
        emb_w = z["m_E_8"][2]
        emb_s = b""
        wz_w = z["m_Wz_8"][2]
        wz_s = b""
        wh_w = z["m_Wh_8"][2]
        wh_s = b""

    if head_bits == 4:
        wc_w = z["m_Wc_4"][2]
        wc_s = z["m_Wcs"][2]
        wf_w = z["m_Wf_4"][2][: n_fine * rb_f]
        wf_s = z["m_Wfs"][2][: n_fine * (F if wc_per_layer else 1)]
    else:
        wc_w = z["m_Wc_8"][2]
        wc_s = b""
        wf_w = z["m_Wf_8"][2][: n_fine * rb_f]
        wf_s = b""

    # Exact byte-length sanity checks
    assert len(emb_w) == V * rb_e, f"emb_w {len(emb_w)} != {V * rb_e}"
    assert len(emb_s) == (V if w_bits == 4 else 0)
    assert len(wz_w) == L * H * rb_w, f"wz_w {len(wz_w)} != {L * H * rb_w}"
    assert len(wz_s) == (L * H if w_bits == 4 else 0)
    assert len(wh_w) == L * H * rb_w, f"wh_w {len(wh_w)} != {L * H * rb_w}"
    assert len(wh_s) == (L * H if w_bits == 4 else 0)
    assert len(wc_w) == n_coarse * rb_c, f"wc_w {len(wc_w)} != {n_coarse * rb_c}"
    assert len(wc_s) == (n_coarse * (L if wc_per_layer else 1) if head_bits == 4 else 0)
    assert len(wf_w) == n_fine * rb_f, f"wf_w {len(wf_w)} != {n_fine * rb_f}"
    assert len(wf_s) == (n_fine * (F if wc_per_layer else 1) if head_bits == 4 else 0)

    # Pack aligned binary sections
    vocab_offs_raw = struct.pack(f"<{V + 1}I", *v_offs)
    vocab_bytes_raw = v_raw
    merges_raw = struct.pack(f"<{2 * n_merges}H", *merges_flat) if n_merges else b""

    # lut.pack: i16[1025] log_sig_q9 | u16[1025] exp_q16 | u8[513] sig_q8 | i8[513] tanh_q7
    lut_pack = (
        build_log_sig_q9_i16()
        + build_exp_q16_u16()
        + build_sig_q8_u8()
        + build_tanh_q7_i8()
    )

    # tree.pack: i16 child_l | i16 child_r | u16 node_bidx_flag | u16 parent_dir | u16 leaf_parent | i16 wh_h3 | u8 node_p1_q8
    tree_pack = (
        struct.pack(f"<{n_nodes}h", *child_l)
        + struct.pack(f"<{n_nodes}h", *child_r)
        + struct.pack(f"<{n_nodes}H", *tinfo["node_bidx_flag"])
        + struct.pack(f"<{n_nodes}H", *tinfo["parent_dir"])
        + struct.pack(f"<{V}H", *tinfo["leaf_parent"])
        + struct.pack(f"<{MD}h", *wh_h3)
        + node_p1_raw
    )

    # bias_gm.pack: i16 bz | i16 bh | i16 bc | i16 bf | i8 gm
    bias_gm_pack = (
        struct.pack(f"<{L * H}h", *bz)
        + struct.pack(f"<{L * H}h", *bh)
        + struct.pack(f"<{n_coarse}h", *bc)
        + (struct.pack(f"<{n_fine}h", *bf) if n_fine else b"")
        + gm_raw
    )

    sec_items: list[tuple[str, bytes]] = [
        ("vocab.offsets", vocab_offs_raw),
        ("vocab.bytes", vocab_bytes_raw),
        ("bpe.merges", merges_raw),
        ("lut.pack", lut_pack),
        ("tree.pack", tree_pack),
        ("bias_gm.pack", bias_gm_pack),
        ("emb.w", emb_w),
        ("emb.s", emb_s),
        ("wz.w", wz_w),
        ("wz.s", wz_s),
        ("wh.w", wh_w),
        ("wh.s", wh_s),
        ("wc.w", wc_w),
        ("wc.s", wc_s),
        ("wf.w", wf_w),
        ("wf.s", wf_s),
    ]

    # Lay out sections starting right after the 256-byte V34B superblock
    cur_off = V34B_HDR_BYTES
    sec_dir: list[tuple[int, int]] = []
    sec_json: dict[str, dict[str, int]] = {}
    payload_parts: list[bytes] = []
    for name, blob in sec_items:
        cur_off = _align16(cur_off)
        if len(blob) == 0:
            sec_dir.append((0, 0))
            sec_json[name] = {"offset": 0, "size": 0}
        else:
            sec_dir.append((cur_off, len(blob)))
            sec_json[name] = {"offset": cur_off, "size": len(blob)}
            payload_parts.append(blob)
            cur_off += len(blob)
    total_payload_bytes = _align16(cur_off)

    cfg_d = {
        "V": V, "n_nodes": n_nodes, "MD": MD,
        "n_coarse": n_coarse, "n_fine": n_fine,
        "L": L, "H": H, "fine_l0": fl0, "fine_layers": F,
        "D_c": D_c, "D_f": D_f,
        "in_rsh": ir, "rsh_c": rc, "rsh_f": rf,
        "w_bits": w_bits, "head_bits": head_bits,
        "use_shift": use_shift, "use_resid": use_resid,
        "wc_per_layer": wc_per_layer, "lowercase": lowercase,
        "head_mask": eff_hm, "h3_win": h3_win if eff_hm == 8 else 0,
        "h3_scale": h3_scale, "h3_smooth_q8": h3_smooth_q8,
        "nl_id": nl_id, "eot_id": eot_id, "space_id": space_id,
        "n_base": n_base, "n_merges": n_merges,
        "vocab_bytes": len(vocab_bytes_raw),
    }

    # Optional golden greedy parity vector via desktop C reference kernel
    golden_info: dict[str, Any] = {}
    if verify_c and golden_prompt:
        p_ids = bpe_encode_py(golden_prompt, vocab, merges, lowercase=bool(lowercase))
        if eot_id >= 0:
            p_ids = [eot_id] + p_ids
        if p_ids:
            g_toks = _generate_golden_c(z, cfg_d, tinfo, p_ids, golden_len)
            if g_toks is not None:
                g_txt = "".join(vocab[t] for t in g_toks)
                golden_info = {
                    "prompt": golden_prompt,
                    "prompt_ids": p_ids,
                    "tokens": g_toks,
                    "text": g_txt,
                }

    # Build JSON header (arch first for fast sniffing; vocab.offsets present for cardputer_sd.py tiny)
    header_obj: dict[str, Any] = {
        "arch": "tsetlin_v34",
        "version": V34B_VERSION,
        "preset": str(meta.get("preset", f"v34_L{L}_H{H}_w{w_bits}h{head_bits}")),
        "config": cfg_d,
        "sections": sec_json,
    }
    if golden_info:
        header_obj["golden"] = {
            "prompt": golden_info["prompt"],
            "prompt_ids": golden_info["prompt_ids"],
            "tokens": golden_info["tokens"],
        }
    hdr_bytes = json.dumps(header_obj, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    data_start = _align16(8 + len(hdr_bytes))
    pad_hdr = data_start - (8 + len(hdr_bytes))
    file_total = data_start + total_payload_bytes

    # Build 256-byte V34B superblock (u32[26] = eot_id + 1, or 0 for legacy \n\n boundary)
    flags = (
        (1 if use_shift else 0)
        | (2 if use_resid else 0)
        | (4 if wc_per_layer else 0)
        | (8 if lowercase else 0)
    )
    eot_id_plus1 = (eot_id + 1) if eot_id >= 0 else 0
    u32_fields = [
        V34B_MAGIC, V34B_VERSION,
        V, n_nodes, MD, n_coarse, n_fine,
        L, H, fl0, F,
        ir, rc, rf,
        w_bits, head_bits, flags,
        eff_hm, cfg_d["h3_win"], h3_scale, h3_smooth_q8,
        nl_id & 0xFFFFFFFF, space_id, n_base, n_merges,
        len(vocab_bytes_raw), eot_id_plus1, 0,
    ]
    assert len(u32_fields) == 28
    for off, sz in sec_dir:
        u32_fields.append(off)
        u32_fields.append(sz)
    # Pad reserved directory slot 16
    u32_fields.extend([0, 0])
    assert len(u32_fields) == 62
    hdr_body = struct.pack("<62I", *u32_fields)
    hdr_crc = zlib.crc32(hdr_body) & 0xFFFFFFFF
    v34b_hdr = hdr_body + struct.pack("<2I", hdr_crc, file_total)
    assert len(v34b_hdr) == V34B_HDR_BYTES

    # Write final PIPX file
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(b"PIPX")
        f.write(struct.pack("<I", len(hdr_bytes)))
        f.write(hdr_bytes)
        if pad_hdr:
            f.write(b"\x00" * pad_hdr)
        assert f.tell() == data_start
        f.write(v34b_hdr)
        cur = V34B_HDR_BYTES
        for name, blob in sec_items:
            if not blob:
                continue
            target = _align16(cur)
            if target > cur:
                f.write(b"\x00" * (target - cur))
                cur = target
            f.write(blob)
            cur += len(blob)
        if total_payload_bytes > cur:
            f.write(b"\x00" * (total_payload_bytes - cur))
        assert f.tell() == file_total

    # Estimate exact Cardputer SRAM footprint (matching v34_eval.c allocations)
    state_ram = (
        3 * L * H
        + (2 * cfg_d["h3_win"] + 4 * n_nodes if eff_hm == 8 and cfg_d["h3_win"] > 0 else 0)
        + 2 * (V + 1) + len(vocab_bytes_raw) + len(merges_raw) + 256
    )
    meta_ram = len(lut_pack) + len(tree_pack) + len(bias_gm_pack) + len(emb_s) + len(wz_s) + len(wh_s) + len(wc_s) + len(wf_s)
    weights_no_emb = len(wz_w) + len(wh_w) + len(wc_w) + len(wf_w)
    sram_sd_emb = meta_ram + state_ram + weights_no_emb
    sram_all_ram = sram_sd_emb + len(emb_w)

    return {
        "out_path": str(out_path),
        "file_bytes": file_total,
        "header_bytes": len(hdr_bytes),
        "data_start": data_start,
        "sram_all_ram": sram_all_ram,
        "sram_sd_emb": sram_sd_emb,
        "emb_bytes": len(emb_w),
        "config": cfg_d,
        "golden": golden_info,
    }


# -------------------------------------------------------------------------
# 6. Synthetic Self-Test (Champion L=4 H=192 w4h4 V=512 Shape)
# -------------------------------------------------------------------------

def _make_synthetic_ckpt(
    path: Path,
    L: int = 4,
    H: int = 192,
    V: int = 512,
    w_bits: int = 4,
    head_bits: int = 4,
    wc_per_layer: int = 1,
    cc: int = 7,
    use_eot: bool = False,
) -> None:
    """Create a deterministic synthetic v34++ checkpoint matching the champion or V=2048 EOT layout."""
    rng = 0x123456789ABCDEF0

    def next_u32() -> int:
        nonlocal rng
        rng ^= (rng >> 12) & 0xFFFFFFFFFFFFFFFF
        rng ^= (rng << 25) & 0xFFFFFFFFFFFFFFFF
        rng ^= (rng >> 27) & 0xFFFFFFFFFFFFFFFF
        return ((rng * 0x2545F4914F6CDD1D) & 0xFFFFFFFFFFFFFFFF) >> 32

    # Base ASCII vocab: optional '\x04' EOT + '\n' + printable 32..126 = 96 or 97 chars, then merges up to V
    base_chars = ([EOT_CHAR] if use_eot else []) + ["\n"] + [chr(c) for c in range(32, 127)]
    eot_id = 0 if use_eot else -1
    nl_id = 1 if use_eot else 0
    first_print = 2 if use_eot else 1
    vocab = list(base_chars)
    cid = {c: i for i, c in enumerate(base_chars)}
    # Add useful English story pairs first so "Once upon a time," exercises BPE merges!
    seed_pairs = [
        (" ", "t"), ("h", "e"), (" ", "a"), ("i", "n"), ("e", "r"), ("o", "n"),
        ("O", "n"), ("c", "e"), ("u", "p"), ("t", "i"), ("m", "e"), (" ", "u"),
        (" ", "o"), (" ", "w"), ("a", "s"), ("n", "d"), ("r", "e"), ("l", "i"),
    ]
    merges: list[tuple[int, int]] = []
    seen_str = set(vocab)
    for ca, cb in seed_pairs:
        if len(vocab) >= V:
            break
        a, b = cid[ca], cid[cb]
        s = vocab[a] + vocab[b]
        if s not in seen_str:
            merges.append((a, b))
            vocab.append(s)
            seen_str.add(s)
    # Chain merges like ("On", "ce"), (" ", "the"), ("ti", "me"), ("up", "on")
    str_to_id = {s: i for i, s in enumerate(vocab)}
    chain_pairs = [("On", "ce"), (" t", "he"), ("up", "on"), (" u", "pon"), ("ti", "me"), (" t", "ime")]
    for sa, sb in chain_pairs:
        if len(vocab) >= V:
            break
        if sa in str_to_id and sb in str_to_id:
            a, b = str_to_id[sa], str_to_id[sb]
            s = sa + sb
            if s not in seen_str:
                merges.append((a, b))
                str_to_id[s] = len(vocab)
                vocab.append(s)
                seen_str.add(s)
    # Fill remaining merges up to V (never merging EOT or newline)
    idx_a = first_print
    idx_b = first_print
    while len(vocab) < V:
        s = vocab[idx_a] + vocab[idx_b]
        if s not in seen_str and EOT_CHAR not in s and "\n" not in s and not s.isspace():
            merges.append((idx_a, idx_b))
            vocab.append(s)
            seen_str.add(s)
        idx_b += 1
        if idx_b >= len(base_chars):
            idx_b = first_print
            idx_a += 1

    # Balanced binary tree of V leaves (depth = ceil(log2(V)))
    n_nodes = V - 1
    MD = int(math.ceil(math.log2(V)))
    child_l = [0] * n_nodes
    child_r = [0] * n_nodes
    for nd in range(n_nodes):
        lc = 2 * nd + 1
        rc = 2 * nd + 2
        child_l[nd] = lc if lc < n_nodes else -(lc - n_nodes + 1)
        child_r[nd] = rc if rc < n_nodes else -(rc - n_nodes + 1)

    # Derive path_len, path_nodes, path_bits
    path_len = [0] * V
    path_nodes = [0] * (V * MD)
    path_bits = [0] * (V * MD)

    def _walk(u: int, pnodes: list[int], pbits: list[int]) -> None:
        for bit, ch in ((0, child_l[u]), (1, child_r[u])):
            pn = pnodes + [u]
            pb = pbits + [bit]
            if ch < 0:
                tok = -(ch + 1)
                path_len[tok] = len(pn)
                for d, (nd_i, b_i) in enumerate(zip(pn, pb)):
                    path_nodes[tok * MD + d] = nd_i
                    path_bits[tok * MD + d] = b_i
            else:
                _walk(ch, pn, pb)

    _walk(0, [], [])

    tinfo = build_tree_tables(V, n_nodes, child_l, child_r, cc)
    n_coarse = tinfo["n_coarse"]
    n_fine = tinfo["n_fine"]
    F = 1
    fl0 = L - 1
    D_c = L * H
    D_f = F * H
    rb_e = (H + 1) // 2 if w_bits == 4 else H
    rb_w = (H + 1) // 2 if w_bits == 4 else H
    rb_c = (L * ((H + 1) // 2) if wc_per_layer else (D_c + 1) // 2) if head_bits == 4 else D_c
    rb_f = (F * ((H + 1) // 2) if wc_per_layer else (D_f + 1) // 2) if head_bits == 4 else D_f

    def rand_nibs(n_bytes: int) -> bytes:
        b = bytearray(n_bytes)
        for i in range(n_bytes):
            lo = (next_u32() % 15) - 7
            hi = (next_u32() % 15) - 7
            b[i] = (lo & 0x0F) | ((hi & 0x0F) << 4)
        return bytes(b)

    def rand_scales(n: int, lo: int = 40, hi: int = 250) -> bytes:
        return bytes(lo + (next_u32() % (hi - lo + 1)) for _ in range(n))

    def rand_i8(n: int, lim: int = 80) -> bytes:
        return struct.pack(f"<{n}b", *(((next_u32() % (2 * lim + 1)) - lim) for _ in range(n)))

    def rand_i16(n: int, lim: int = 180) -> bytes:
        return struct.pack(f"<{n}h", *(((next_u32() % (2 * lim + 1)) - lim) for _ in range(n)))

    v_blobs = [s.encode("utf-8") for s in vocab]
    v_offs = [0]
    for vb in v_blobs:
        v_offs.append(v_offs[-1] + len(vb))
    v_raw = b"".join(v_blobs)
    merges_flat = [x for p in merges for x in p]

    cfg = [V, L, H, F, cc, 15, 10, 10, 9, fl0, w_bits, head_bits, 1, 1, 1, wc_per_layer]
    meta = {
        "backend": "v34",
        "preset": f"synth_L{L}_H{H}_w{w_bits}h{head_bits}" + ("_eot" if use_eot else ""),
        "case": "mixed",
        "vocab_size": V,
    }

    arrays: dict[str, tuple[str, tuple[int, ...], bytes]] = {
        "backend": ("|u1", (3,), b"v34"),
        "meta_json": ("|u1", (len(json.dumps(meta)),), json.dumps(meta).encode("utf-8")),
        "v_raw": ("|u1", (len(v_raw),), v_raw),
        "v_offs": ("<i4", (len(v_offs),), struct.pack(f"<{len(v_offs)}i", *v_offs)),
        "merges": ("<u2", (len(merges), 2), struct.pack(f"<{len(merges_flat)}H", *merges_flat)),
        "tree_V": ("<i4", (), struct.pack("<i", V)),
        "tree_nn": ("<i4", (), struct.pack("<i", n_nodes)),
        "tree_MD": ("<i4", (), struct.pack("<i", MD)),
        "tree_avg": ("<f8", (), struct.pack("<d", float(MD))),
        "child_l": ("<i4", (n_nodes,), struct.pack(f"<{n_nodes}i", *child_l)),
        "child_r": ("<i4", (n_nodes,), struct.pack(f"<{n_nodes}i", *child_r)),
        "path_len": ("|u1", (V,), bytes(path_len)),
        "path_nodes": ("<i4", (V, MD), struct.pack(f"<{V * MD}i", *path_nodes)),
        "path_bits": ("|u1", (V, MD), bytes(path_bits)),
        "bias_init_q6": ("<i4", (n_nodes,), struct.pack(f"<{n_nodes}i", *([0] * n_nodes))),
        "tok_c64": ("<u8", (V,), struct.pack(f"<{V}Q", *([0] * V))),
        "tok_bloom": ("<u2", (V,), struct.pack(f"<{V}H", *([0] * V))),
        "is_content": ("|u1", (V,), bytes([1] * V)),
        "tok_tier": ("|u1", (V,), bytes([0] * V)),
        "parity_toks": ("<u2", (0,), b""),
        "nl_id": ("<i4", (), struct.pack("<i", nl_id)),
        "eot_id": ("<i4", (), struct.pack("<i", eot_id)),
        "m_cfg": ("<i4", (len(cfg),), struct.pack(f"<{len(cfg)}i", *cfg)),
        "m_node_p1_q8": ("|u1", (n_nodes,), rand_scales(n_nodes, 64, 192)),
        "m_bz_8": ("<i2", (L, H), rand_i16(L * H, 120)),
        "m_bh_8": ("<i2", (L, H), rand_i16(L * H, 90)),
        "m_gm_8": ("|i1", (L, H), struct.pack(f"<{L * H}b", *(40 + (next_u32() % 80) for _ in range(L * H)))),
        "m_bc_8": ("<i2", (n_coarse,), rand_i16(n_coarse, 150)),
        "m_bf_8": ("<i2", (max(1, n_fine),), rand_i16(max(1, n_fine), 150)),
        "m_wh_8": ("<i2", (5, MD), rand_i16(5 * MD, 96)),
    }
    if w_bits == 4:
        arrays["m_E_4"] = ("|u1", (V, rb_e), rand_nibs(V * rb_e))
        arrays["m_Es"] = ("|u1", (V,), rand_scales(V, 80, 145))
        arrays["m_Wz_4"] = ("|u1", (L, H, rb_w), rand_nibs(L * H * rb_w))
        arrays["m_Wzs"] = ("|u1", (L, H), rand_scales(L * H, 80, 240))
        arrays["m_Wh_4"] = ("|u1", (L, H, rb_w), rand_nibs(L * H * rb_w))
        arrays["m_Whs"] = ("|u1", (L, H), rand_scales(L * H, 80, 240))
    else:
        arrays["m_E_8"] = ("|i1", (V, H), rand_i8(V * H))
        arrays["m_Wz_8"] = ("|i1", (L, H, H), rand_i8(L * H * H))
        arrays["m_Wh_8"] = ("|i1", (L, H, H), rand_i8(L * H * H))

    if head_bits == 4:
        arrays["m_Wc_4"] = ("|u1", (n_coarse, rb_c), rand_nibs(n_coarse * rb_c))
        arrays["m_Wcs"] = ("|u1", (n_coarse * (L if wc_per_layer else 1),), rand_scales(n_coarse * (L if wc_per_layer else 1), 80, 255))
        arrays["m_Wf_4"] = ("|u1", (max(1, n_fine), rb_f), rand_nibs(max(1, n_fine) * rb_f))
        arrays["m_Wfs"] = ("|u1", (max(1, n_fine) * (F if wc_per_layer else 1),), rand_scales(max(1, n_fine) * (F if wc_per_layer else 1), 80, 255))
    else:
        arrays["m_Wc_8"] = ("|i1", (n_coarse, D_c), rand_i8(n_coarse * D_c))
        arrays["m_Wf_8"] = ("|i1", (max(1, n_fine), D_f), rand_i8(max(1, n_fine) * D_f))

    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as zf:
        for k, (descr, shape, raw) in arrays.items():
            zf.writestr(f"{k}.npy", write_npy_bytes(descr, shape, raw))


def main() -> None:
    ap = argparse.ArgumentParser(description="Export v34/v34++ .npz checkpoint to Pip-Cardputer PIPX .bin")
    ap.add_argument("--ckpt", type=str, default="", help="Input v34 inference .npz checkpoint path")
    ap.add_argument("--out", type=str, default="/tmp/tsetlin_v34.bin", help="Output PIPX .bin file path")
    ap.add_argument("--gen-head-mask", type=int, default=8, help="Induction head mask for Cardputer: 8 (H3-only, default) or 0 (backbone-only)")
    ap.add_argument("--h3-win", type=int, default=1024, help="H3 Dirichlet cache window (default: 1024)")
    ap.add_argument("--h3-scale", type=int, default=64, help="H3 Dirichlet count scale (default: 64)")
    ap.add_argument("--h3-smooth-q8", type=int, default=256, help="H3 Dirichlet prior smoothness in Q8 (default: 256)")
    ap.add_argument("--golden-prompt", type=str, default="Once upon a time,", help="Prompt for golden greedy parity vector")
    ap.add_argument("--golden-len", type=int, default=32, help="Number of golden greedy tokens to embed")
    ap.add_argument("--no-verify-c", action="store_true", help="Skip desktop C reference golden-token verification")
    ap.add_argument("--self-test", action="store_true", help="Generate synthetic V=512 champion-shape checkpoint and test export")
    ap.add_argument("--self-test-v2048-eot", action="store_true", help="Generate synthetic V=2048 L=5 H=96 cc=7 EOT checkpoint and test export")
    args = ap.parse_args()

    if args.self_test or args.self_test_v2048_eot:
        tmp_dir = Path(tempfile.gettempdir())
        if args.self_test_v2048_eot:
            syn_npz = tmp_dir / "v34_synth_v2048_eot.npz"
            _make_synthetic_ckpt(syn_npz, L=5, H=96, V=2048, w_bits=4, head_bits=4, wc_per_layer=1, cc=7, use_eot=True)
        else:
            syn_npz = tmp_dir / "v34_synth_champion.npz"
            _make_synthetic_ckpt(syn_npz, L=4, H=192, V=512, w_bits=4, head_bits=4, wc_per_layer=1, cc=7, use_eot=False)
        syn_bin = Path(args.out)
        info = export_v34_to_pipx(
            syn_npz, syn_bin,
            gen_head_mask=args.gen_head_mask,
            h3_win=args.h3_win,
            h3_scale=args.h3_scale,
            h3_smooth_q8=args.h3_smooth_q8,
            golden_prompt=args.golden_prompt,
            golden_len=args.golden_len,
            verify_c=not args.no_verify_c,
        )
        raw = syn_bin.read_bytes()
        assert raw[:4] == b"PIPX"
        hlen = struct.unpack_from("<I", raw, 4)[0]
        assert raw[8] == ord("{") and hlen + 8 <= len(raw)
        assert b'"vocab.offsets"' in raw[:65536]
        assert b'"arch":"tsetlin_v34"' in raw[:128]
        cfg = info["config"]
        if args.self_test_v2048_eot:
            assert cfg["V"] == 2048 and cfg["eot_id"] == 0 and cfg["nl_id"] == 1
        print(
            f"[SELF-TEST PASS] {syn_bin} ({info['file_bytes']:,} B = {info['file_bytes']/1024:.2f} KiB) | "
            f"V={cfg['V']} L={cfg['L']} H={cfg['H']} eot={cfg['eot_id']}"
        )
        print(
            f"  Cardputer SRAM estimate: {info['sram_sd_emb']/1024:.1f} KiB (E_4 on SD, {info['emb_bytes']/1024:.1f} KiB) | "
            f"{info['sram_all_ram']/1024:.1f} KiB (all in RAM)"
        )
        if info["golden"]:
            print(f"  Golden prompt IDs ({len(info['golden']['prompt_ids'])}): {info['golden']['prompt_ids']}")
            print(f"  Golden greedy ({len(info['golden']['tokens'])} toks): {info['golden']['tokens'][:12]}...")
        return

    if not args.ckpt:
        ap.error("--ckpt is required unless --self-test or --self-test-v2048-eot is set")

    info = export_v34_to_pipx(
        Path(args.ckpt), Path(args.out),
        gen_head_mask=args.gen_head_mask,
        h3_win=args.h3_win,
        h3_scale=args.h3_scale,
        h3_smooth_q8=args.h3_smooth_q8,
        golden_prompt=args.golden_prompt,
        golden_len=args.golden_len,
        verify_c=not args.no_verify_c,
    )
    cfg = info["config"]
    print(f"[EXPORT OK] {info['out_path']}")
    print(
        f"  Arch: tsetlin_v34 | L={cfg['L']} H={cfg['H']} F={cfg['fine_layers']} fl0={cfg['fine_l0']} "
        f"V={cfg['V']} w{cfg['w_bits']}h{cfg['head_bits']} sh={cfg['use_shift']} res={cfg['use_resid']} "
        f"pl={cfg['wc_per_layer']} hm={cfg['head_mask']} h3_win={cfg['h3_win']} eot={cfg['eot_id']}"
    )
    print(
        f"  File: {info['file_bytes']:,} B ({info['file_bytes']/1024:.2f} KiB) | "
        f"JSON hdr={info['header_bytes']} B | data_start={info['data_start']}"
    )
    print(
        f"  Cardputer SRAM: {info['sram_sd_emb']/1024:.1f} KiB with E_4 streamed from SD "
        f"(or {info['sram_all_ram']/1024:.1f} KiB all in RAM)"
    )
    if info["golden"]:
        shown = info["golden"]["text"].replace("\n", "\\n").replace(EOT_CHAR, "<EOT>")
        print(f"  Golden greedy ({len(info['golden']['tokens'])} toks) for {info['golden']['prompt']!r}:")
        print(f"    -> {shown!r}")


if __name__ == "__main__":
    main()
