#!/usr/bin/env bash
# run_comp_showdown.sh — Path A (comp_tm_scale.c, strictly 0-FP) Desktop Showdown Runner
#
# Runs comp_tm_scale across the exact same Option B 3x3 Scaling Grid (14m / 64m / 256m x 6M / 25M / 100M),
# 30Mx3 Sequential Continual Track (Wiki -> UltraChat -> FineWeb-Edu, zero replay, zero task IDs),
# and Idle 1-Core Cold-DRAM Decode Latency Sweep (W = 512, 2048, 4096), dropping results directly into
# the existing results_desktop_v16384/ directory so summarize_scaling.py produces a unified 4-way
# scoreboard against your already-computed unified_tm_scale + GPU Transformer FP32 & BF16 JSONs
# (zero PyTorch re-training required!).
#
# Quick start on 16-core Ryzen 9 desktop (reuses existing data/v16384 and results_desktop_v16384):
#   THREADS=16 V=16384 bash run_comp_showdown.sh
#
# Fast preview (14m + 64m first, then 256m later; resumable by default):
#   TIERS="14m 64m" CONT_TIERS="64m" THREADS=16 V=16384 bash run_comp_showdown.sh
#   TIERS="256m"    CONT_TIERS="256m" THREADS=16 V=16384 bash run_comp_showdown.sh

set -euo pipefail

V="${V:-16384}"
THREADS="${THREADS:-$(nproc)}"
OUT_DIR="${OUT_DIR:-results_desktop_v${V}}"
DATA_DIR="${DATA_DIR:-data/v${V}}"
TIERS="${TIERS:-14m 64m 256m}"
BUDGETS="${BUDGETS:-6m 25m 100m}"
CONT_TIERS="${CONT_TIERS:-64m 256m}"
CB_WEIGHT="${CB_WEIGHT:-3}"
CB_ASYM="${CB_ASYM:-0}"
CB_CTX_CAP="${CB_CTX_CAP:-8192}"
MOE_MODE="${MOE_MODE:-0}"
FORCE="${FORCE:-0}"

mkdir -p "$OUT_DIR"

# Auto-detect existing codebook built by run_scaling_grid.sh
CB_BIN="${CB_BIN:-}"
if [ -z "$CB_BIN" ]; then
    CAND1="${DATA_DIR}/cb_120m_m1024_w${CB_WEIGHT}_a${CB_ASYM}_c${CB_CTX_CAP}.bin"
    CAND2="${DATA_DIR}/cb_120m_ctx8k.bin"
    if [ -f "$CAND1" ]; then
        CB_BIN="$CAND1"
    elif [ -f "$CAND2" ]; then
        CB_BIN="$CAND2"
    else
        FIRST_CB="$(ls -1 "${DATA_DIR}"/cb_*.bin 2>/dev/null | head -n 1 || true)"
        if [ -n "$FIRST_CB" ]; then
            CB_BIN="$FIRST_CB"
        fi
    fi
fi

if [ -z "$CB_BIN" ] || [ ! -f "$CB_BIN" ] || [ ! -f "${DATA_DIR}/lm_train.u16" ]; then
    echo "ERROR: Expected prepared corpora and codebook in ${DATA_DIR}/." >&2
    echo "Run run_scaling_grid.sh first (or set DATA_DIR=/path/to/data CB_BIN=/path/to/cb.bin)." >&2
    exit 1
fi

echo "========================================================================"
echo " Path A Showdown (comp_tm_scale, strictly 0-FP) | V=${V} THREADS=${THREADS}"
echo " Data: ${DATA_DIR} | Codebook: ${CB_BIN}"
echo " Results: ${OUT_DIR} (appending alongside existing TF & unified-TM JSONs)"
echo "========================================================================"

# 1. Compile comp_tm_scale.c with strict warnings + 0-FP assembly audit
echo "[1/4] Compiling comp_tm_scale (0-FP) ..."
gcc -O3 -std=c99 -Wall -Wextra -Werror -Wmaybe-uninitialized -march=native -pthread comp_tm_scale.c -o comp_tm_scale
if command -v objdump >/dev/null 2>&1; then
    FP_ASM="$(objdump -d comp_tm_scale | grep -Ec '\b(addss|addsd|subss|subsd|mulss|mulsd|divss|divsd|sqrtss|sqrtsd|vaddss|vaddsd|vmulss|vmulsd|vdivss|vdivsd|vfmadd|cvtsi2ss|cvtsi2sd|cvttss2si|cvttsd2si|fadd|fmul|fdiv)\b' || true)"
    echo "  0-FP assembly audit: FP_ASM=${FP_ASM}"
    if [ "$FP_ASM" != "0" ]; then
        echo "ERROR: Floating-point instructions detected in comp_tm_scale!" >&2
        exit 1
    fi
fi

budget_to_toks() {
    case "$1" in
        1m)   echo 1000000 ;;
        3m)   echo 3000000 ;;
        6m)   echo 6000000 ;;
        10m)  echo 10000000 ;;
        25m)  echo 25000000 ;;
        100m) echo 100000000 ;;
        *)    echo "$1" ;;
    esac
}

# 2. 3x3 Log-Spaced Scaling Grid (14m / 64m / 256m x 6M / 25M / 100M)
echo "[2/4] Running comp_tm_scale 3x3 Scaling Grid (W=512,2048,4096) ..."
for TIER in $TIERS; do
    for BUD in $BUDGETS; do
        MAXT="$(budget_to_toks "$BUD")"
        COMP_JSON="${OUT_DIR}/grid_comp_${TIER}_${BUD}.json"
        if [ ! -f "$COMP_JSON" ] || [ "$FORCE" = "1" ]; then
            echo "  --> [Comp-TM 0-FP] tier=${TIER} budget=${BUD} (${MAXT} tok, threads=${THREADS}, moe=${MOE_MODE})"
            ./comp_tm_scale --tier "$TIER" --moe-mode "$MOE_MODE" --threads "$THREADS" \
                --arm "comp_${TIER}_${BUD}" \
                --cb "$CB_BIN" --vocab "${DATA_DIR}/vocab.txt" \
                --train "${DATA_DIR}/lm_train.u16" --max-train "$MAXT" \
                --val "${DATA_DIR}/lm_val.u16" --val-bytes "${DATA_DIR}/lm_val_bytes.u8" \
                --val-tag "${DATA_DIR}/lm_val_tag.u8" \
                --eval-W 512,2048,4096 --json "$COMP_JSON"
        else
            echo "  --> [skip] ${COMP_JSON} already exists (FORCE=1 to overwrite)"
        fi
    done
done

# 3. 30M x 3 Sequential Continual Learning Track (zero replay, zero task IDs)
echo "[3/4] Running comp_tm_scale 30M x 3 Sequential Continual Learning Track ..."
for TIER in $CONT_TIERS; do
    CCONT_JSON="${OUT_DIR}/cont_comp_${TIER}.json"
    if [ ! -f "$CCONT_JSON" ] || [ "$FORCE" = "1" ]; then
        echo "  --> [Comp-TM Continual] tier=${TIER} (30M x 3, consolidate=1, threads=${THREADS})"
        ./comp_tm_scale --tier "$TIER" --moe-mode "$MOE_MODE" --threads "$THREADS" \
            --continual 1 --consolidate 1 --arm "cont_comp_${TIER}" \
            --cb "$CB_BIN" --vocab "${DATA_DIR}/vocab.txt" \
            --domA-train "${DATA_DIR}/domA_wiki_train.u16" --domA-val "${DATA_DIR}/domA_wiki_val.u16" --domA-val-bytes "${DATA_DIR}/domA_wiki_val_bytes.u8" \
            --domB-train "${DATA_DIR}/domB_chat_train.u16" --domB-val "${DATA_DIR}/domB_chat_val.u16" --domB-val-bytes "${DATA_DIR}/domB_chat_val_bytes.u8" \
            --domC-train "${DATA_DIR}/domC_fwe_train.u16"  --domC-val "${DATA_DIR}/domC_fwe_val.u16"  --domC-val-bytes "${DATA_DIR}/domC_fwe_val_bytes.u8" \
            --max-train 30000000 --json "$CCONT_JSON"
    else
        echo "  --> [skip] ${CCONT_JSON} already exists"
    fi
done

# 4. Idle 1-Core Cold-DRAM Decode Latency Sweep (strictly sequential, 1 thread)
echo "[4/4] Running Idle 1-Core Cold-DRAM Decode Latency Sweep (W=512,2048,4096) ..."
for TIER in $TIERS; do
    LAT_JSON="${OUT_DIR}/comp_lat_${TIER}.json"
    if [ ! -f "$LAT_JSON" ] || [ "$FORCE" = "1" ]; then
        ./comp_tm_scale --tier "$TIER" --moe-mode "$MOE_MODE" --threads 1 \
            --arm "comp_lat_${TIER}" --cb "$CB_BIN" --vocab "${DATA_DIR}/vocab.txt" \
            --val "${DATA_DIR}/lm_val.u16" --bench-decode 1000 --eval-W 512,2048,4096 \
            --json "$LAT_JSON"
    else
        echo "  --> [skip] ${LAT_JSON} already exists"
    fi
done

# Regenerate unified 4-way scaling report (Comp-TM vs Unified-TM vs FP32 TF vs BF16 TF)
python3 summarize_scaling.py --results-dir "$OUT_DIR" --out "${OUT_DIR}/SCALING_REPORT.md"
echo "Done! Unified 4-way report at: ${OUT_DIR}/SCALING_REPORT.md"
