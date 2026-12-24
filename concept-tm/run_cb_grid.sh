#!/usr/bin/env bash
# Codebook-resolution grid: corpus (10M TinyStories-mix vs 105M wide) x weighting x layout.
set -u
cd "$(dirname "$0")"
run() { # arm data maxtrain weight asym refl
  ./cb_build --data "$2" --max-train "$3" --weight "$4" --asym "$5" --reflective "$6" --seed 42 \
    --save "data/cb_$1.bin" --arm "$1" --json "results_cb_$1.json" > "logs_cb_$1.txt" 2>&1
}
W=data/wide_train.u16
T=data/train_words.u16
{ run ts_w0_a0 $T 10000000 0 0 1 & run ts_w1_a0 $T 10000000 1 0 1 & run ts_w2_a0 $T 10000000 2 0 1 & run ts_w0_a1 $T 10000000 0 1 1 & wait; }
{ run wide_w0_a0 $W 0 0 0 1 & run wide_w1_a0 $W 0 1 0 1 & run wide_w2_a0 $W 0 2 0 1 & run wide_w3_a0 $W 0 3 0 1 & wait; }
{ run wide_w0_a1 $W 0 0 1 1 & run wide_w1_a1 $W 0 1 1 1 & run wide_w2_a1 $W 0 2 1 1 & run wide_w3_a1 $W 0 3 1 1 & wait; }
grep -h "AUROC" logs_cb_*.txt
