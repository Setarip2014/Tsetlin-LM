#!/usr/bin/env bash
# run_scaling_grid.sh — Option B Full 3x3 Scaling Curve + 30Mx3 Continual + Cold-DRAM Latency Harness
#
# Designed for a 16-core CPU + 16 GB VRAM CUDA GPU desktop (e.g. Ryzen 9 + RTX 5070 Ti).
# Resumable by default: skips any arm whose output JSON already exists (set FORCE=1 to overwrite).
#
# Quick start on desktop:
#   DOWNLOAD=1 THREADS=16 V=16384 bash run_scaling_grid.sh
#
# Optional overrides:
#   TIERS="14m 64m 256m"         BUDGETS="6m 25m 100m"        CONT_TIERS="64m 256m"
#   CB_WEIGHT=0  CB_ASYM=1       POS=rope   COMPILE=1         OUT_DIR=results_desktop

set -euo pipefail

V="${V:-16384}"
THREADS="${THREADS:-$(nproc)}"
RAW_DIR="${RAW_DIR:-./raw_parquet}"
if [ -d "/home/antigravity/wide_raw" ] && [ "$RAW_DIR" = "./raw_parquet" ]; then
    RAW_DIR="/home/antigravity/wide_raw"
fi
DOWNLOAD="${DOWNLOAD:-0}"
OUT_DIR="${OUT_DIR:-results_desktop_v${V}}"
DATA_DIR="${DATA_DIR:-data/v${V}}"
TIERS="${TIERS:-14m 64m 256m}"
BUDGETS="${BUDGETS:-6m 25m 100m}"
CONT_TIERS="${CONT_TIERS:-64m 256m}"
CB_WEIGHT="${CB_WEIGHT:-3}"
CB_ASYM="${CB_ASYM:-0}"
CB_CTX_CAP="${CB_CTX_CAP:-8192}"
POS="${POS:-rope}"
COMPILE="${COMPILE:-1}"
FORCE="${FORCE:-0}"

mkdir -p "$OUT_DIR"

echo "========================================================================"
echo " Option B Scaling-Law Showdown  |  V=${V}  THREADS=${THREADS}  POS=${POS}"
echo " Data: ${DATA_DIR}  |  Results: ${OUT_DIR}"
echo "========================================================================"

# 1. Build all three C99 binaries
echo "[1/6] Compiling cb_build_scale, unified_tm_scale (0-FP), and bench_tf_decode_scale ..."
gcc -O3 -std=c99 -Wall -Wextra -Werror -march=native -pthread cb_build_scale.c -o cb_build_scale
gcc -O3 -std=c99 -Wall -Wextra -Werror -march=native -pthread unified_tm_scale.c -o unified_tm_scale
gcc -O3 -march=native -ffast-math bench_tf_decode_scale.c -o bench_tf_decode_scale -lm

# 2. Prepare 120M codebook + 100M LM train + 500K W=4096 val + 30Mx3 continual data
if [ ! -f "${DATA_DIR}/lm_train.u16" ] || [ ! -f "${DATA_DIR}/domC_fwe_train.u16" ] || [ "$FORCE" = "1" ]; then
    echo "[2/6] Preparing V=${V} scaling & continual corpora ..."
    DL_FLAG=""
    if [ "$DOWNLOAD" = "1" ]; then DL_FLAG="--download"; fi
    python3 prep_scaling_data.py --V "$V" --raw-dir "$RAW_DIR" --out-dir "$DATA_DIR" \
        --cb-tokens 120000000 --lm-tokens 100000000 --val-tokens 500000 \
        --cont-tokens 30000000 --cont-val-tokens 200000 $DL_FLAG
else
    echo "[2/6] Reusing existing ${DATA_DIR} corpora (set FORCE=1 to rebuild)."
fi

# 3. Build 120M M=1024 K=64 codebook on all CPU cores
CB_BIN="${DATA_DIR}/cb_120m_m1024_w${CB_WEIGHT}_a${CB_ASYM}_c${CB_CTX_CAP}.bin"
CB_JSON="${OUT_DIR}/cb_120m_v${V}_w${CB_WEIGHT}_a${CB_ASYM}_c${CB_CTX_CAP}.json"
if [ ! -f "$CB_BIN" ] || [ "$FORCE" = "1" ]; then
    echo "[3/6] Building 120M M=1024 K=64 codebook (weight=${CB_WEIGHT}, asym=${CB_ASYM}, ctx-cap=${CB_CTX_CAP}, threads=${THREADS}) ..."
    ./cb_build_scale --data "${DATA_DIR}/cb_corpus.u16" --vocab "${DATA_DIR}/vocab.txt" \
        --save "$CB_BIN" --json "$CB_JSON" --M 1024 --K 64 \
        --weight "$CB_WEIGHT" --asym "$CB_ASYM" --ctx-cap "$CB_CTX_CAP" --threads "$THREADS" \
        --arm "cb120m_v${V}_w${CB_WEIGHT}_a${CB_ASYM}_c${CB_CTX_CAP}"
else
    echo "[3/6] Reusing existing codebook ${CB_BIN}."
fi

# 4. Run 3x3 Log-Spaced Scaling Grid (14m / 64m / 256m  x  6M / 25M / 100M)
echo "[4/6] Running 3x3 Scaling Grid (Tsetlin 0-FP vs Modern CUDA TF FP32 & BF16) ..."
COMPILE_FLAG=""
if [ "$COMPILE" = "1" ]; then COMPILE_FLAG="--compile"; fi

budget_to_toks() {
    case "$1" in
        6m)   echo 6000000 ;;
        25m)  echo 25000000 ;;
        100m) echo 100000000 ;;
        *)    echo "$1" ;;
    esac
}

for TIER in $TIERS; do
    for BUD in $BUDGETS; do
        MAXT="$(budget_to_toks "$BUD")"

        # 4a. Unified Tsetlin LM (0-FP, multi-threaded CPU)
        TM_JSON="${OUT_DIR}/grid_tm_${TIER}_${BUD}.json"
        if [ ! -f "$TM_JSON" ] || [ "$FORCE" = "1" ]; then
            echo "  --> [TM 0-FP] tier=${TIER} budget=${BUD} (${MAXT} tok, threads=${THREADS})"
            ./unified_tm_scale --tier "$TIER" --threads "$THREADS" --arm "tm_${TIER}_${BUD}" \
                --cb "$CB_BIN" --vocab "${DATA_DIR}/vocab.txt" --counts "${DATA_DIR}/counts.u32" \
                --train "${DATA_DIR}/lm_train.u16" --max-train "$MAXT" \
                --val "${DATA_DIR}/lm_val.u16" --val-bytes "${DATA_DIR}/lm_val_bytes.u8" \
                --val-tag "${DATA_DIR}/lm_val_tag.u8" --gen "${DATA_DIR}/gen_test.ugen" \
                --eval-W 512,2048,4096 --autopsy-t2 1 --json "$TM_JSON"
        fi

        # 4b. Modern CUDA Transformer — FP32 byte parity
        FP_JSON="${OUT_DIR}/grid_tf_fp32_${TIER}_${BUD}.json"
        if [ ! -f "$FP_JSON" ] || [ "$FORCE" = "1" ]; then
            echo "  --> [TF FP32 parity] tier=${TIER} budget=${BUD} (${MAXT} tok)"
            python3 train_transformer_scale.py --tier "$TIER" --parity fp32 --V "$V" --pos "$POS" \
                --arm "tf_fp32_${TIER}_${BUD}" --vocab "${DATA_DIR}/vocab.txt" \
                --train "${DATA_DIR}/lm_train.u16" --max-train "$MAXT" \
                --val "${DATA_DIR}/lm_val.u16" --val-bytes "${DATA_DIR}/lm_val_bytes.u8" \
                --val-tag "${DATA_DIR}/lm_val_tag.u8" --gen "${DATA_DIR}/gen_test.ugen" \
                --eval-W 512,2048,4096 $COMPILE_FLAG --json "$FP_JSON"
        fi

        # 4c. Modern CUDA Transformer — BF16 byte parity (~2x params at same MiB!)
        BF_JSON="${OUT_DIR}/grid_tf_bf16_${TIER}_${BUD}.json"
        INT8_FLAG="--int8-eval 0"
        if [ "$TIER" = "256m" ] && [ "$BUD" = "100m" ]; then INT8_FLAG="--int8-eval 1"; fi
        if [ ! -f "$BF_JSON" ] || [ "$FORCE" = "1" ]; then
            echo "  --> [TF BF16 parity] tier=${TIER} budget=${BUD} (${MAXT} tok)"
            python3 train_transformer_scale.py --tier "$TIER" --parity bf16 --V "$V" --pos "$POS" \
                --arm "tf_bf16_${TIER}_${BUD}" --vocab "${DATA_DIR}/vocab.txt" \
                --train "${DATA_DIR}/lm_train.u16" --max-train "$MAXT" \
                --val "${DATA_DIR}/lm_val.u16" --val-bytes "${DATA_DIR}/lm_val_bytes.u8" \
                --val-tag "${DATA_DIR}/lm_val_tag.u8" --gen "${DATA_DIR}/gen_test.ugen" \
                --eval-W 512,2048,4096 $INT8_FLAG $COMPILE_FLAG --json "$BF_JSON"
        fi
    done
done

# 5. Continual Learning Track: 30M Wiki -> 30M UltraChat -> 30M FineWeb-Edu (zero replay, zero task IDs)
echo "[5/6] Running 30M x 3 Sequential Continual Learning Track ..."
for TIER in $CONT_TIERS; do
    CTM_JSON="${OUT_DIR}/cont_tm_${TIER}.json"
    if [ ! -f "$CTM_JSON" ] || [ "$FORCE" = "1" ]; then
        ./unified_tm_scale --tier "$TIER" --threads "$THREADS" --continual 1 --consolidate 1 \
            --arm "cont_tm_${TIER}" --cb "$CB_BIN" --vocab "${DATA_DIR}/vocab.txt" --counts "${DATA_DIR}/counts.u32" \
            --domA-train "${DATA_DIR}/domA_wiki_train.u16" --domA-val "${DATA_DIR}/domA_wiki_val.u16" --domA-val-bytes "${DATA_DIR}/domA_wiki_val_bytes.u8" \
            --domB-train "${DATA_DIR}/domB_chat_train.u16" --domB-val "${DATA_DIR}/domB_chat_val.u16" --domB-val-bytes "${DATA_DIR}/domB_chat_val_bytes.u8" \
            --domC-train "${DATA_DIR}/domC_fwe_train.u16"  --domC-val "${DATA_DIR}/domC_fwe_val.u16"  --domC-val-bytes "${DATA_DIR}/domC_fwe_val_bytes.u8" \
            --max-train 30000000 --json "$CTM_JSON"
    fi
    for PARITY in fp32 bf16; do
        CTF_JSON="${OUT_DIR}/cont_tf_${PARITY}_${TIER}.json"
        if [ ! -f "$CTF_JSON" ] || [ "$FORCE" = "1" ]; then
            python3 train_transformer_scale.py --tier "$TIER" --parity "$PARITY" --V "$V" --pos "$POS" \
                --continual 1 --arm "cont_tf_${PARITY}_${TIER}" --vocab "${DATA_DIR}/vocab.txt" \
                --domA-train "${DATA_DIR}/domA_wiki_train.u16" --domA-val "${DATA_DIR}/domA_wiki_val.u16" --domA-val-bytes "${DATA_DIR}/domA_wiki_val_bytes.u8" \
                --domB-train "${DATA_DIR}/domB_chat_train.u16" --domB-val "${DATA_DIR}/domB_chat_val.u16" --domB-val-bytes "${DATA_DIR}/domB_chat_val_bytes.u8" \
                --domC-train "${DATA_DIR}/domC_fwe_train.u16"  --domC-val "${DATA_DIR}/domC_fwe_val.u16"  --domC-val-bytes "${DATA_DIR}/domC_fwe_val_bytes.u8" \
                --max-train 30000000 --eval-W 512 $COMPILE_FLAG --json "$CTF_JSON"
        fi
    done
done

# 6. Idle 1-Core Cold-DRAM Autoregressive Decode Latency Sweep (14m / 64m / 256m x W=512, 2048, 4096)
LAT_JSON="${OUT_DIR}/cold_dram_latency.json"
if [ ! -f "$LAT_JSON" ] || [ "$FORCE" = "1" ]; then
    echo "[6/6] Running Idle 1-Core Cold-DRAM Decode Latency Sweep ..."
    python3 bench_cold_dram.py --V "$V" --cb "$CB_BIN" --vocab "${DATA_DIR}/vocab.txt" \
        --counts "${DATA_DIR}/counts.u32" --val "${DATA_DIR}/lm_val.u16" --out "$LAT_JSON"
fi

# Generate full scaling report + power-law slopes
python3 summarize_scaling.py --results-dir "$OUT_DIR" --out "${OUT_DIR}/SCALING_REPORT.md"
echo "Done! Full report at: ${OUT_DIR}/SCALING_REPORT.md"
