#!/usr/bin/env bash
# run_m5_showdown.sh — One-Command 1M-Parameter Chat Showdown for Apple Silicon (M5 Pro) & Linux
#
# Trains and benchmarks a ~0.99M-parameter Strictly 0-FP Compositional Tsetlin LM (comp_tm_chat.c)
# head-to-head against a ~1.02M-parameter Modern Causal Transformer (PyTorch MPS/CUDA/CPU)
# on 20M tokens of clean, zero-TinyStories conversational English (V=2048 lossless BPE),
# then prints the full scoreboard + sample transcripts and drops you into the live chat arena!
#
# Quick start on MacBook M5 Pro:
#   bash run_m5_showdown.sh
#
# Optional overrides:
#   TRAIN_TOKENS=10000000  CONT_TOKENS=2000000  THREADS=12  DEVICE=mps  CHAT=1  FORCE_TM=1  FORCE=0

set -euo pipefail

OS="$(uname -s)"
if [ "$OS" = "Darwin" ]; then
    DEFAULT_THREADS="$(sysctl -n hw.ncpu)"
    CC_BIN="${CC:-clang}"
    if echo 'int main(void){return 0;}' | "$CC_BIN" -O3 -mcpu=native -x c - -o /tmp/_cc_probe 2>/dev/null; then
        ARCH_FLAG="-mcpu=native"
    else
        ARCH_FLAG=""
    fi
    rm -f /tmp/_cc_probe
else
    DEFAULT_THREADS="$(nproc)"
    CC_BIN="${CC:-gcc}"
    if echo 'int main(void){return 0;}' | "$CC_BIN" -O3 -march=native -x c - -o /tmp/_cc_probe 2>/dev/null; then
        ARCH_FLAG="-march=native"
    else
        ARCH_FLAG=""
    fi
    rm -f /tmp/_cc_probe
fi

python3 -c "import torch, numpy, pyarrow, sentencepiece" 2>/dev/null || {
    echo "Missing Python packages. Install with:" >&2
    echo "  pip install torch numpy pyarrow sentencepiece" >&2
    exit 1
}

THREADS="${THREADS:-$DEFAULT_THREADS}"
TRAIN_TOKENS="${TRAIN_TOKENS:-20000000}"
VAL_TOKENS="${VAL_TOKENS:-200000}"
CONT_TOKENS="${CONT_TOKENS:-2000000}"
DEVICE="${DEVICE:-auto}"
CHAT="${CHAT:-1}"
FORCE="${FORCE:-0}"
FORCE_TM="${FORCE_TM:-0}"

mkdir -p data checkpoints results

echo "========================================================================"
echo "  M5 Pro 1M-Parameter Showdown | 0-FP Tsetlin v2 vs. Modern Transformer"
echo "  OS=${OS}  CC=${CC_BIN}  THREADS=${THREADS}  TRAIN=${TRAIN_TOKENS} tok  DEVICE=${DEVICE}"
echo "========================================================================"

# 1. Compile strictly 0-FP C99 binary (Apple Silicon arm64 or x86_64)
echo "[1/6] Compiling comp_tm_chat v2 (strictly 0-FP) ..."
"$CC_BIN" -O3 -std=c99 -Wall -Wextra -Werror $ARCH_FLAG -pthread comp_tm_chat.c -o comp_tm_chat

if [ "$OS" = "Darwin" ] && command -v otool >/dev/null 2>&1; then
    FP_ASM="$(otool -tV comp_tm_chat | awk '{print $2}' | grep -Ec '^(fadd|fsub|fmul|fdiv|fsqrt|fmadd|fmsub|scvtf|ucvtf|fcvtzs)$' || true)"
    echo "  0-FP arm64 assembly audit: FP_ASM=${FP_ASM}"
    if [ "$FP_ASM" != "0" ]; then echo "ERROR: FP instructions detected!" >&2; exit 1; fi
elif command -v objdump >/dev/null 2>&1; then
    FP_ASM="$(objdump -d comp_tm_chat | awk -F'\t' 'NF>=3{print $3}' | awk '{print $1}' | grep -Ec '^(addss|addsd|subss|subsd|mulss|mulsd|divss|divsd|sqrtss|sqrtsd|vaddss|vaddsd|vmulss|vmulsd|vdivss|vdivsd|vfmadd.*|cvtsi2ss|cvtsi2sd|cvttss2si|cvttsd2si|fadd|fmul|fdiv)$' || true)"
    echo "  0-FP x86 assembly audit: FP_ASM=${FP_ASM}"
    if [ "$FP_ASM" != "0" ]; then echo "ERROR: FP instructions detected!" >&2; exit 1; fi
fi

# 2. Prepare pure-chat V=2048 BPE corpus
if [ ! -f "data/train_chat.u16" ] || [ ! -f "data/spm_chat2048.model" ] || [ "$FORCE" = "1" ]; then
    echo "[2/6] Downloading & building clean pure-chat V=2048 BPE corpus (zero TinyStories) ..."
    python3 prep_chat_1m.py --out-dir data --train-tokens "$TRAIN_TOKENS" --val-tokens "$VAL_TOKENS" --cont-tokens "$CONT_TOKENS"
else
    echo "[2/6] Reusing existing data/ pure-chat corpus (FORCE=1 to rebuild)."
fi

# Auto-upgrade old v1 checkpoint cleanly (reuses data/ and existing Transformer checkpoint!)
if [ -f "checkpoints/tm_1m.ctm" ] && [ "$FORCE" = "0" ] && [ "$FORCE_TM" = "0" ]; then
    CK_MAGIC="$(dd if=checkpoints/tm_1m.ctm bs=4 count=1 2>/dev/null | tr -dc 'A-Za-z0-9' || true)"
    if [ "$CK_MAGIC" != "CTM3" ]; then
        echo "  [upgrade] Legacy checkpoint (${CK_MAGIC:-unknown}) detected -> upgrading Tsetlin to v2 (reusing data/ & Transformer)."
        FORCE_TM=1
    fi
fi

# 3. Train & benchmark 1M Tsetlin v2 (0-FP, multi-core CPU)
if [ ! -f "checkpoints/tm_1m.ctm" ] || [ ! -f "results/tm_1m.json" ] || [ "$FORCE" = "1" ] || [ "$FORCE_TM" = "1" ]; then
    echo "[3/6] Training 1M 0-FP Tsetlin v2 (${THREADS} CPU threads, ${TRAIN_TOKENS} tok) ..."
    ./comp_tm_chat --threads "$THREADS" --max-train "$TRAIN_TOKENS" --eval-W 256,1024 \
        --save checkpoints/tm_1m.ctm --json results/tm_1m.json --arm tm_1m
else
    echo "[3/6] Reusing checkpoints/tm_1m.ctm (FORCE_TM=1 or FORCE=1 to retrain)."
fi

if [ ! -f "results/tm_1m_lat.json" ] || [ "$FORCE" = "1" ] || [ "$FORCE_TM" = "1" ]; then
    echo "  --> Running idle 1-core Tsetlin decode latency benchmark (W=256,1024) ..."
    ./comp_tm_chat --load checkpoints/tm_1m.ctm --bench-decode 500 --eval-W 256,1024 \
        --json results/tm_1m_lat.json --arm tm_1m_lat
fi

# 4. Train & benchmark 1M Modern Causal Transformer (PyTorch MPS / CUDA / CPU)
if [ ! -f "checkpoints/tf_1m.pt" ] || [ ! -f "results/tf_1m.json" ] || [ "$FORCE" = "1" ]; then
    echo "[4/6] Training 1M Modern Causal Transformer (device=${DEVICE}, ${TRAIN_TOKENS} tok) ..."
    python3 train_tf_1m.py --device "$DEVICE" --max-train "$TRAIN_TOKENS" --eval-W 256,1024 \
        --bench-decode 300 --save checkpoints/tf_1m.pt --json results/tf_1m.json --arm tf_1m
else
    echo "[4/6] Reusing checkpoints/tf_1m.pt (FORCE=1 to retrain)."
fi

# 5. Zero-Replay Continual Learning Track (Domain A Everyday Chat -> Domain B Factual Q&A)
echo "[5/6] Running Zero-Replay Continual Learning Track (${CONT_TOKENS} tok/domain) ..."
if [ ! -f "results/cont_tm_1m.json" ] || [ "$FORCE" = "1" ] || [ "$FORCE_TM" = "1" ]; then
    ./comp_tm_chat --threads "$THREADS" --continual 1 --consolidate 1 --max-train "$CONT_TOKENS" \
        --json results/cont_tm_1m.json --arm cont_tm_1m
fi
if [ ! -f "results/cont_tf_1m.json" ] || [ "$FORCE" = "1" ]; then
    python3 train_tf_1m.py --device "$DEVICE" --continual 1 --batch-size 16 --max-train "$CONT_TOKENS" \
        --json results/cont_tf_1m.json --arm cont_tf_1m
fi

# 6. Side-by-Side Scoreboard + 6-Prompt Transcript + Interactive Chat Arena
echo "[6/6] Generating Side-by-Side Scoreboard & Sample Transcripts ..."
python3 arena.py --device "$DEVICE" --results-dir results --report results/M5_SHOWDOWN_REPORT.md --batch

echo ""
echo "Full Markdown report saved to: results/M5_SHOWDOWN_REPORT.md"
if [ "$CHAT" = "1" ]; then
    echo "Launching interactive side-by-side chat arena (Ctrl-C or /quit to exit) ..."
    python3 arena.py --device "$DEVICE"
fi
