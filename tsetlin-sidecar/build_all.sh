#!/usr/bin/env bash
# build_all.sh — Compile & 0-FP Audit Play A (tm_memd) and Play B (libtm_drafter + tm_drafter)
#                natively for Apple Silicon (arm64 macOS) or Linux (x86_64).

set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
OS="$(uname -s)"

if [ "$OS" = "Darwin" ]; then
    CC_BIN="${CC:-clang}"
    ARCH_FLAG="-mcpu=native"
    SHLIB_EXT="dylib"
else
    CC_BIN="${CC:-gcc}"
    ARCH_FLAG="-march=native"
    SHLIB_EXT="so"
fi

if ! echo 'int main(void){return 0;}' | "$CC_BIN" -O3 $ARCH_FLAG -x c - -o /tmp/_ts_probe 2>/dev/null; then
    ARCH_FLAG=""
fi
rm -f /tmp/_ts_probe

echo "========================================================================"
echo "  Building Tsetlin Sidecar Suite (Play A + Play B) | OS=${OS} CC=${CC_BIN}"
echo "========================================================================"

echo "[1/2] Compiling Play A: playA_memd/tm_memd (strictly 0-FP) ..."
"$CC_BIN" -O3 -std=c99 -Wall -Wextra -Werror $ARCH_FLAG \
    "$ROOT/playA_memd/tm_memd.c" -o "$ROOT/playA_memd/tm_memd"

echo "[2/2] Compiling Play B: playB_spec/libtm_drafter.${SHLIB_EXT} & tm_drafter (strictly 0-FP) ..."
"$CC_BIN" -O3 -std=c99 -Wall -Wextra -Werror $ARCH_FLAG -shared -fPIC \
    "$ROOT/playB_spec/tm_drafter.c" -o "$ROOT/playB_spec/libtm_drafter.${SHLIB_EXT}"
"$CC_BIN" -O3 -std=c99 -Wall -Wextra -Werror $ARCH_FLAG -DTM_DRAFTER_MAIN \
    "$ROOT/playB_spec/tm_drafter.c" -o "$ROOT/playB_spec/tm_drafter"

audit_bin() {
    local bin="$1"
    local fp="0"
    if [ "$OS" = "Darwin" ] && command -v otool >/dev/null 2>&1; then
        fp="$(otool -tV "$bin" | awk '{print $2}' | grep -Ec '^(fadd|fsub|fmul|fdiv|fsqrt|fmadd|fmsub|scvtf|ucvtf|fcvtzs)$' || true)"
    elif command -v objdump >/dev/null 2>&1; then
        fp="$(objdump -d "$bin" | awk -F'\t' 'NF>=3{print $3}' | awk '{print $1}' | grep -Ec '^(addss|addsd|subss|subsd|mulss|mulsd|divss|divsd|sqrtss|sqrtsd|vaddss|vaddsd|vmulss|vmulsd|vdivss|vdivsd|vfmadd.*|cvtsi2ss|cvtsi2sd|cvttss2si|cvttsd2si|fadd|fmul|fdiv)$' || true)"
    fi
    echo "  0-FP audit $(basename "$bin"): FP_ASM=${fp}"
    if [ "$fp" != "0" ]; then
        echo "ERROR: Floating-point instructions found in $bin!" >&2
        exit 1
    fi
}

audit_bin "$ROOT/playA_memd/tm_memd"
audit_bin "$ROOT/playB_spec/libtm_drafter.${SHLIB_EXT}"
audit_bin "$ROOT/playB_spec/tm_drafter"

echo "Build + 0-FP assembly audit PASSED!"
