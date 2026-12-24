#!/usr/bin/env bash
# Downstream evaluation of candidate codebooks: Wall 2 suite (concept_tm --load-codebook)
# and Wall 3 Task 1 / Task 2 (2-hop) / 3-hop (kv_attn_tm --cb), identical flags to Wall 3.
set -u
cd "$(dirname "$0")/.."
CBS="${CBS:-simhash2_10m wide_w0_a0 wide_w3_a0 ts_w0_a1 wide_w0_a1 wide_w3_a1 wide_w3_a0_r0}"
D=kv-attn-tm/data
one() {
  local cb=$1 f=concept-tm/data/cb_$1.bin
  ./concept-tm/concept_tm --mode simhash --load-codebook "$f" --data-dir concept-tm/data \
      --arm "cbw2_$cb" > "concept-tm/logs_cbw2_$cb.txt" 2>&1
  ./kv-attn-tm/kv_attn_tm --cb "$f" --train $D/t1_train_A_512.w3bin --val $D/t1_val_A_512.w3bin \
      --test $D/t1_test_B_512.w3bin --test2 $D/t1_test_B_2048.w3bin --ticks 1 --bench-reps 1 \
      --json "concept-tm/results_cbw3_t1_$cb.json" > "concept-tm/logs_cbw3_t1_$cb.txt" 2>&1
  ./kv-attn-tm/kv_attn_tm --cb "$f" --train $D/t2_train_A_2hop.w3bin --val $D/t2_val_A_2hop.w3bin \
      --test $D/t2_test_B_2hop.w3bin --ticks 2 --bench-reps 1 \
      --json "concept-tm/results_cbw3_t2_$cb.json" > "concept-tm/logs_cbw3_t2_$cb.txt" 2>&1
  ./kv-attn-tm/kv_attn_tm --cb "$f" --train $D/t2_train_A_3hop.w3bin --test $D/t2_test_B_3hop.w3bin \
      --ticks 2 --bench-reps 1 \
      --json "concept-tm/results_cbw3_3hop_$cb.json" > "concept-tm/logs_cbw3_3hop_$cb.txt" 2>&1
}
set -- $CBS
while [ $# -gt 0 ]; do
  { for k in 1 2 3 4; do [ $# -gt 0 ] && { one "$1" & shift; }; done; wait; }
done
for cb in $CBS; do
  printf "%-16s " "$cb"
  for t in t1 t2 3hop; do
    python3 -c "import json,sys; d=json.load(open('concept-tm/results_cbw3_${t}_$cb.json')); print('${t}=%.2f%%' % (d['test_acc_x100']/100), end=' ')"
  done
  grep -h -o "t0=[0-9.]*%" "concept-tm/logs_cbw3_t1_$cb.txt" | head -1 | tr '\n' ' '
  echo
done
