#!/usr/bin/env python3
"""
Codegen pure-integer LUT header `hd_luts.h` for `hd_tm.c`.
Contains ZERO floating-point types, constants, or math words in the emitted C header.
"""

from __future__ import annotations

import math
from pathlib import Path

HD_DIR = Path(__file__).resolve().parent
OUT_H = HD_DIR / "hd_luts.h"


def make_sig_lut(sig_div: float) -> list[int]:
    lut = [0] * 129
    lut[64] = 2048
    for k in range(1, 65):
        val = int(round(4096.0 / (1.0 + math.exp(-float(k) / sig_div))))
        val = max(1, min(4095, val))
        lut[64 + k] = val
        lut[64 - k] = 4096 - val
    return lut


def make_nll_q32_lut() -> list[int]:
    scale = float(1 << 32)
    lut = [0] * 4096
    lut[0] = 12 * (1 << 32)  # unused guard; pq is always in [1, 4095]
    for pq in range(1, 4096):
        bits = -math.log2(float(pq) / 4096.0)
        lut[pq] = int(round(bits * scale))
    return lut


def format_array(name: str, ctype: str, vals: list[int], per_line: int = 8, suffix: str = "") -> str:
    lines = [f"static const {ctype} {name}[{len(vals)}] = {{"]
    for i in range(0, len(vals), per_line):
        chunk = ", ".join(f"{v}{suffix}" for v in vals[i : i + per_line])
        lines.append(f"    {chunk},")
    lines.append("};")
    return "\n".join(lines)


def main() -> None:
    # Provide three calibrated Q12 sigmoid LUT scales:
    # mode 0: div=16 (default, vv in [-64,64] -> [-4.0, +4.0], P in [0.018, 0.982])
    # mode 1: div=12 (sharper, vv in [-64,64] -> [-5.33, +5.33], P in [0.005, 0.995])
    # mode 2: div=20 (softer,  vv in [-64,64] -> [-3.2, +3.2], P in [0.039, 0.961])
    sig16 = make_sig_lut(16.0)
    sig12 = make_sig_lut(12.0)
    sig20 = make_sig_lut(20.0)
    sig24 = make_sig_lut(24.0)
    sig28 = make_sig_lut(28.0)
    nll = make_nll_q32_lut()

    parts = [
        "#ifndef HD_LUTS_H",
        "#define HD_LUTS_H",
        "",
        "#include <stdint.h>",
        "",
        "/* Auto-generated pure-integer Q12 probability and Q32 bit-cost LUTs. */",
        "",
        format_array("SIG_LUT_16", "uint16_t", sig16, per_line=16),
        "",
        format_array("SIG_LUT_12", "uint16_t", sig12, per_line=16),
        "",
        format_array("SIG_LUT_20", "uint16_t", sig20, per_line=16),
        "",
        format_array("SIG_LUT_24", "uint16_t", sig24, per_line=16),
        "",
        format_array("SIG_LUT_28", "uint16_t", sig28, per_line=16),
        "",
        format_array("NLL_Q32_LUT", "uint64_t", nll, per_line=4, suffix="ULL"),
        "",
        "#endif /* HD_LUTS_H */",
        "",
    ]
    OUT_H.write_text("\n".join(parts), encoding="utf-8")
    print(f"[luts] Wrote {OUT_H} ({OUT_H.stat().st_size:,} B)")
    print(f"[luts] SIG_LUT_16[0]={sig16[0]}, [64]={sig16[64]}, [128]={sig16[128]}")
    print(f"[luts] SIG_LUT_12[0]={sig12[0]}, [64]={sig12[64]}, [128]={sig12[128]}")
    print(f"[luts] NLL_Q32_LUT[2048]={nll[2048]} (exact 2^32={1<<32})")


if __name__ == "__main__":
    main()
