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
| **v6** | `tsetlin_lm_v6_tinystories.py` | Direct transfer of v5 (`lit_count^2`, `T=160`, `s=16.0`) to real TinyStories (`4000` steps × 6 epochs) | 5,120 (`40×128`) | `21.6%` (ep 2) | `33.0%` | `5.022` (`tau=10`) | `1.8` | `18.2 KB` rules (dense `200.0 KB`) | `108.6s` |
| **v7** | `tsetlin_lm_v7_tinystories.py` | Coalesced multi-scale TM: `O(W)` sparse eval, match-gated Type-I (no forgetting), signed `int8` `W` + class bias, hapax recycling, balanced multi-neg feedback (`54k` steps × 6 epochs) | 5,120 shared | `58.7%` (ep 5) | `77.9%` | `2.215` (`tau=40`) | `3.9` | `237.8 KB` full / `112.3 KB` pruned (`\|W\|>=3`, `57.8%` Top-1, `2.222` BPB) | `200.9s` |
| **v8** | `tsetlin_lm_v8_recurrent.py` | 16-bit sticky TTL discourse/structural recurrent state (16 B SRAM) + 640 recurrent clauses + mutually exclusive 5-byte story-ring echo + 4-epoch frozen balanced Granmo calibration + pure-integer Top-4 sampler | 5,120 loc + 640 rec | **`60.3%`** (FRZ 3) | **`80.5%`** | **`2.028`** (`tau=60`) | `3.9` | `303.6 KB` full / **`156.0 KB` pruned** (`\|W\|>=3`, `60.1%` Top-1, `80.3%` Top-3, `2.035` BPB) | `391.6s` |

*(Reference exact n-gram ceilings on this exact `2,048`-char val slice: unigram `18.5%` / `4.237` BPB, 3-gram `55.2%` / `2.180` BPB, 5-gram `58.3%` / `2.463` BPB across 20,431 contexts.)*

## Highlight Output (v8 — Recurrent Bitwise State + Story Echo, Zero Floats / Zero Backprop)

```text
Loaded 120,000 chars from HuggingFace roneneldan/TinyStories
Device: cpu | Vocab: 40 chars | Window: 8 | Local Clauses: 5120 | Recurrent Clauses: 640 (16-bit state) | Story Echo: True
Phase1 Ep 1/4 | Top-1:  56.3% | Top-3:  73.9% | Calib BPB: 2.438 (tau=40) | Avg Lits:  3.9 | w_echo=[11, 36, 72, 72, 120] |  52.4s
Phase1 Ep 2/4 | Top-1:  57.8% | Top-3:  76.3% | Calib BPB: 2.290 (tau=40) | Avg Lits:  3.9 | w_echo=[15, 39, 72, 74, 115] |  98.5s
Phase1 Ep 3/4 | Top-1:  59.1% | Top-3:  77.6% | Calib BPB: 2.193 (tau=40) | Avg Lits:  3.9 | w_echo=[15, 24, 56, 55, 123] | 142.6s
Phase1 Ep 4/4 | Top-1:  59.1% | Top-3:  78.1% | Calib BPB: 2.178 (tau=50) | Avg Lits:  3.9 | w_echo=[6, 32, 54, 60, 101] | 185.8s
Phase2 FRZ 1/4 | Top-1:  59.4% | Top-3:  79.6% | Calib BPB: 2.099 (tau=60) | w_echo=[23, 62, 103, 102, 124] | 238.2s
Phase2 FRZ 2/4 | Top-1:  59.5% | Top-3:  79.7% | Calib BPB: 2.087 (tau=60) | w_echo=[28, 50, 90, 113, 126] | 290.0s
Phase2 FRZ 3/4 | Top-1:  60.3% | Top-3:  80.0% | Calib BPB: 2.051 (tau=60) | w_echo=[23, 52, 101, 104, 125] | 341.2s
Phase2 FRZ 4/4 | Top-1:  60.0% | Top-3:  80.5% | Calib BPB: 2.028 (tau=60) | w_echo=[24, 42, 92, 89, 125] | 391.6s

ESP32-S3 Footprint (5,743 active clauses, avg 3.9 lits, 16-byte state, 5-byte echo):
  Rules (sparse uint16):   54.5 KB
  Full int8 W (sparse):   249.1 KB  (Total: 303.6 KB)
  Pruned |W|>=3 (sparse): 101.5 KB  (Total: 156.0 KB) -> Top-1:  60.1% | Top-3:  80.3% | Calib BPB: 2.035 (tau=60)

--- Long-Range Entity & Pronoun Consistency (Pure Boolean + Integer) ---
Prompt 'once upon a time, there was a little girl named lily. '
  [GREEDY] -> once upon a time, there was a little girl named lily. she loved to play with her to play. she was very happy to her mommy was very saw a picked to help her mommy, lily was so happy. sh
Prompt 'once upon a time, there was a little boy named max. '
  [GREEDY] -> once upon a time, there was a little boy named max. max was so happy to see and they played the boy named timmy. timmy was so happy. tim was sad because his back the ball and tried t

--- Sample Learned Recurrent State Boolean Rules ---
  [hits=1669, w=+47 -> 'g'] IF pos[-3]==' ' AND pos[-2]=='t' AND pos[-1]=='o' AND STATE[plural_subj]
  [hits=2446, w=+44 -> 'g'] IF pos[-2]=='i' AND pos[-1]=='n' AND STATE[long_word]
  [hits=1194, w=+35 -> 'n'] IF pos[-3]=='t' AND pos[-2]=='h' AND pos[-1]=='e' AND STATE[after_conj]
  [hits=2117, w=+42 -> '\n'] IF pos[-2]=='.' AND pos[-1]=='\n' AND STATE[past_first_sent]
  [hits= 529, w=+40 -> '\n'] IF pos[-2]=='.' AND pos[-1]=='"' AND STATE[past_first_sent]
```

## Highlight Output (v5 — 6-Phrase Corpus, Quadratic Specificity Voting)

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

Full verbatim run logs for all eight iterations are saved in [`logs/`](logs/).

## Running Locally

```bash
pip install torch datasets
python3 tsetlin_lm_v5_quadratic.py        # 6-phrase byte-level corpus
python3 tsetlin_lm_v7_tinystories.py      # 120k TinyStories (local-only coalesced TM)
python3 tsetlin_lm_v8_recurrent.py        # 120k TinyStories (recurrent state + story echo + int Top-k)
```
