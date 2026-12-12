# Tsetlin-LM

Pure boolean/integer **Tsetlin Machine** character-level language modeling experiments — **zero floating-point weights and zero backpropagation at inference** — tested on the 6-phrase byte-level English corpus (`V = 24` chars, context `window = 8`).

## Experiment Progression (CPU, PyTorch 2.15.0+cpu)

| Version | Script | Architecture & Key Changes | Clauses | `T` / `s` | Peak Val Acc | Final Val Acc | Avg Lits/Clause | Runtime |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **v1** | `tsetlin_lm_v1_coalesced.py` | Coalesced TM (`[x, NOT x]`, 384 literals), shared clause pool with int16 weights `W` | 512 total | `20` / `5.0` | `54.8%` (ep 5) | `49.9%` (ep 6) | `1.0` | `29.9s` |
| **v2** | `tsetlin_lm_v2_multiclass.py` | Multi-Class TM: dedicated +1/−1 clauses per char, positive literals only (192), empty clauses suppressed, 5% Type-II subsampling | 64/class | `12` / `20.0` | `65.4%` (ep 6) | `65.4%` (ep 6) | `4.1` | `20.8s` |
| **v3** | `tsetlin_lm_v3_specificity_hardneg.py` | v2 + linear specificity weighting (`lit_count`) in `predict` + hard-negative mining in `step_sample` | 64/class | `12` / `20.0` | `76.7%` (ep 5) | `76.5%` (ep 6) | `4.1` | `33.4s` |
| **v4** | `tsetlin_lm_v4_single_seed.py` | Specificity-weighted training score (`_class_score_and_fire`), wake at most 1 empty clause per step to prevent cloning, 2× clauses | 128/class | `40` / `12.0` | `87.3%` (ep 4) | `84.0%` (ep 6) | `2.4` | `48.9s` |
| **v5** | `tsetlin_lm_v5_quadratic.py` | Quadratic integer specificity voting (`lit_count^2`), `n_states - 1` init, 8 epochs | 128/class | `160` / `16.0` | **`94.6%`** (ep 4) | `92.3%` (ep 8) | `2.6` | `61.4s` |

## Real TinyStories Stress Test (`roneneldan/TinyStories`, 120,000 chars, `V = 40`, `W = 8`)

| Version | Script | Key Changes | Clauses | Peak Top-1 | Top-3 | Best Calib BPB | Avg Lits | Sparse Footprint | Runtime |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **v6** | `tsetlin_lm_v6_tinystories.py` | Direct transfer of v5 (`lit_count^2`, `T=160`, `s=16.0`) to real TinyStories (`4000` steps × 6 epochs) | 128/class | `21.6%` (ep 2) | `33.0%` | `5.022` (`tau=10`) | `1.8` | `18.2 KB` (3,278 active) | `108.6s` |

## Highlight Output (v5 — Quadratic Specificity Voting)

```text
Running Multi-Class Tsetlin LM v5 on cpu...
Epoch 1/8 | Val Acc:  88.1% | Avg Literals/Clause:  1.5 | Elapsed:  8.5s
Epoch 2/8 | Val Acc:  90.6% | Avg Literals/Clause:  2.0 | Elapsed: 16.4s
Epoch 3/8 | Val Acc:  90.4% | Avg Literals/Clause:  2.2 | Elapsed: 24.0s
Epoch 4/8 | Val Acc:  94.6% | Avg Literals/Clause:  2.4 | Elapsed: 31.6s
Epoch 5/8 | Val Acc:  93.2% | Avg Literals/Clause:  2.5 | Elapsed: 39.1s
Epoch 6/8 | Val Acc:  93.1% | Avg Literals/Clause:  2.6 | Elapsed: 46.7s
Epoch 7/8 | Val Acc:  93.7% | Avg Literals/Clause:  2.6 | Elapsed: 54.1s
Epoch 8/8 | Val Acc:  92.3% | Avg Literals/Clause:  2.6 | Elapsed: 61.4s

--- Pure Boolean Logic Generation (Zero Floats, Zero Backprop) ---
Prompt 'the cat ' -> the cat sat on the cardputer. the sun rosembehind s e b yiy liy imy hmy hmy hmy hmy hmy 
Prompt 'pip runs' -> pip runs fast on the cardputer. the sun rosembehind s e b yiy liy imy hmy hmy hmy hmy hm
Prompt 'if x is ' -> if x is two then yeis fourm  m  tca xnpi dv nm pm pm pm pm pm pm pm pm pm pm pm pm pm pm

Sample learned rules voting FOR 't':
  [weight=64] IF pos[-8]=='n' AND pos[-7]==' ' AND pos[-6]=='t' AND pos[-5]=='h' AND pos[-4]=='e' AND pos[-3]==' ' AND pos[-2]=='m' AND pos[-1]=='a'
  [weight=16] IF pos[-8]==' ' AND pos[-7]=='o' AND pos[-2]=='d' AND pos[-1]==' '
  [weight=36] IF pos[-7]==' ' AND pos[-6]=='t' AND pos[-5]=='h' AND pos[-4]=='e' AND pos[-3]==' ' AND pos[-1]=='a'
  [weight=25] IF pos[-5]=='t' AND pos[-4]==' ' AND pos[-3]=='o' AND pos[-2]=='n' AND pos[-1]==' '
  [weight= 9] IF pos[-6]==' ' AND pos[-5]=='x' AND pos[-1]==' '
```

Full verbatim run logs for all five iterations are saved in [`logs/`](logs/).

## Running Locally

```bash
pip install torch
python3 tsetlin_lm_v5_quadratic.py
```
