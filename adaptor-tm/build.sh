#!/usr/bin/env bash
# build.sh — Compile & Strictly 0-FP Audit Adaptor-TM (libadaptor_core.so/.dylib & adaptor_bench)
#            natively for Apple Silicon (arm64 macOS) or Linux (x86_64).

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

if ! echo 'int main(void){return 0;}' | "$CC_BIN" -O3 $ARCH_FLAG -x c - -o /tmp/_ad_probe 2>/dev/null; then
    ARCH_FLAG=""
fi
rm -f /tmp/_ad_probe

echo "========================================================================"
echo "  Building Adaptor-TM Core (0-FP C99) | OS=${OS} CC=${CC_BIN}"
echo "========================================================================"

# 1. Source-level 0-FP grep audit
GREP_HITS="$({ grep -En '\b(float|double|math\.h|sin|cos|exp|log|sqrt|pow|fabs)\b' "$ROOT/adaptor_core.c" || true; } | { grep -Ev '^\s*([/*]|//|\*)' || true; } | wc -l | tr -d ' ')"
echo "  Source 0-FP grep audit: GREP_HITS=${GREP_HITS}"
if [ "$GREP_HITS" != "0" ]; then
    echo "ERROR: Floating-point tokens found in adaptor_core.c!" >&2
    grep -En '\b(float|double|math\.h|sin|cos|exp|log|sqrt|pow|fabs)\b' "$ROOT/adaptor_core.c" | grep -Ev '^\s*([/*]|//|\*)' >&2
    exit 1
fi

# 2. Build shared library + CLI bench
"$CC_BIN" -O3 -std=c99 -Wall -Wextra -Werror $ARCH_FLAG -shared -fPIC \
    "$ROOT/adaptor_core.c" -o "$ROOT/libadaptor_core.${SHLIB_EXT}"
"$CC_BIN" -O3 -std=c99 -Wall -Wextra -Werror $ARCH_FLAG -DADAPTOR_CLI \
    "$ROOT/adaptor_core.c" -o "$ROOT/adaptor_bench"

audit_bin() {
    local bin="$1"
    local fp="0"
    if [ "$OS" = "Darwin" ] && command -v otool >/dev/null 2>&1; then
        fp="$(otool -tV "$bin" | awk '{print $2}' | grep -Ec '^(fadd|fsub|fmul|fdiv|fsqrt|fmadd|fmsub|scvtf|ucvtf|fcvtzs)$' || true)"
    elif command -v objdump >/dev/null 2>&1; then
        fp="$(objdump -d "$bin" | awk -F'\t' 'NF>=3{print $3}' | awk '{print $1}' | grep -Ec '^(addss|addsd|subss|subsd|mulss|mulsd|divss|divsd|sqrtss|sqrtsd|vaddss|vaddsd|vmulss|vmulsd|vdivss|vdivsd|vfmadd.*|cvtsi2ss|cvtsi2sd|cvttss2si|cvttsd2si|fadd|fmul|fdiv)$' || true)"
    fi
    echo "  0-FP asm audit $(basename "$bin"): FP_ASM=${fp}"
    if [ "$fp" != "0" ]; then
        echo "ERROR: Floating-point instructions found in $bin!" >&2
        exit 1
    fi
}

audit_bin "$ROOT/libadaptor_core.${SHLIB_EXT}"
audit_bin "$ROOT/adaptor_bench"

# 3. Cross-compiler portability check if clang is also installed on Linux
if [ "$OS" != "Darwin" ] && command -v clang >/dev/null 2>&1; then
    clang -O3 -std=c99 -Wall -Wextra -Werror -shared -fPIC \
        "$ROOT/adaptor_core.c" -o /tmp/libadaptor_core_clang.so
    audit_bin /tmp/libadaptor_core_clang.so
    rm -f /tmp/libadaptor_core_clang.so
fi

echo "Adaptor-TM Build + 0-FP Audit PASSED!"
