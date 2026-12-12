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

## Real TinyStories Stress Test (`roneneldan/TinyStories`, exact same held-out 12,000-byte val slice, True Lossless BPB)

| Version | Script | Key Changes | Clauses | Peak Top-1 | Top-3 | Best True BPB | Avg Lits | Sparse Footprint | Runtime |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **v6** | `tsetlin_lm_v6_tinystories.py` | Direct transfer of v5 (`lit_count^2`, `T=160`, `s=16.0`) to real TinyStories (`108k` train, byte `V=40`) | 5,120 (`40×128`) | `21.6%` | `33.0%` | `5.022` (`tau=10`) | `1.8` | `18.2 KB` rules (dense `200.0 KB`) | `108.6s` |
| **v7** | `tsetlin_lm_v7_tinystories.py` | Coalesced multi-scale TM: `O(W)` sparse eval, match-gated Type-I (no forgetting), signed `int8` `W` + class bias, hapax recycling, balanced multi-neg feedback (`108k` train, byte `V=40`) | 5,120 shared | `58.7%` | `77.9%` | `2.215` (`tau=40`) | `3.9` | `112.3 KB` pruned (`\|W\|>=3`, `2.222` BPB) | `200.9s` |
| **v8** | `tsetlin_lm_v8_recurrent.py` | 16-bit sticky TTL discourse/structural recurrent state (16 B SRAM) + 640 recurrent clauses + mutually exclusive 5-byte story-ring echo + frozen balanced Granmo calibration (`108k` train, byte `V=40`) | 5,120 loc + 640 rec | `60.3%` | `80.5%` | `2.028` (`tau=60`) | `3.9` | `156.0 KB` pruned (`\|W\|>=3`, `2.035` BPB) | `391.6s` |
| **v9** | `tsetlin_lm_v9_syntactic.py` | Word-Boundary BPE-256 (`2.46 B/tok`, `W=6`) + unsupervised 24-bit boolean POS signatures + skip-grams + 16-bit recurrent discourse state + 3-byte story echo (`108k` train) | 9,216 | `38.8%` tok | `51.3%` tok | `1.911` (`tau=50`) | `2.7` | `300.7 KB` (`\|W\|>=4`, `1.932` BPB) | `383.1s` |
| **v10** | `tsetlin_lm_v10_deep_pos.py` | **2-Layer Popcount-POS (24 unsupervised 64-bit `bit_count()` grammar clusters)** + **Word-Boundary BPE-512 (`2.97 B/tok`)** + 2-/3-word POS frame clauses + direct 16-bit `W_state` discourse matrix + 3B story echo + pure-`int32` `predict_one_int` (`606k` strictly disjoint train) | 12,288 + 16 state | `33.1%` tok (`2.97 B/tok`) | `44.7%` tok | `1.756` (`Val-12KB 1.585`) | `2.6` | `251.6 KB` (`\|W\|>=6`, `1.846` / `1.677`) / `442.7 KB` (`\|W\|>=4`, `1.802` / `1.626`) | `473.5s` |
| **v11** | `tsetlin_lm_v11_boltzmann.py` | **Pure-Integer Q16 `EXP_LUT` Boltzmann Tsetlin feedback** (eliminates Granmo `tanh` distortion) + `O(1)` anchored boolean dispatch (`38,259` clauses across 14 tiers) + integer L1 shrinkage + magnitude-first `int8` pruning & 1-epoch pure-integer masked recalibration (`606k` strictly disjoint train) | 38,259 + 16 state | **`42.9%`** (2KB) / **`42.7%`** (12KB) | **`60.1%`** (12KB) | **`1.430`** (2KB) / **`1.286`** (12KB) | `2.8` | **`251.4 KB`** (`1.416` 12KB) / **`442.4 KB`** (`1.347` 12KB) / **`1,024.0 KB`** (`1.305` 12KB) | `348.1s` (5 ep) |

*(Reference exact n-gram ceilings on this exact `2,048`-byte val slice: byte unigram `4.237` BPB, byte 3-gram `2.180` BPB, byte 5-gram `2.463` BPB across 20,431 contexts.)*

## 3-Way Matched Control: Modified Kneser-Ney vs. ~266k Gated-DeltaNet vs. v10 / v11 Tsetlin-LM

Strictly apples-to-apples on the **exact same** 606,002-byte disjoint TinyStories train split, **exact same** lossless `WordBoundaryBPE-512` tokenizer (`2.97 B/tok`), and **exact same** held-out 12,000-byte validation slice (`Val-2KB` = 711 toks / 2,048 B; `Val-12KB` = 4,036 toks / 11,985 B), measured on the same CPU (`tsetlin_lm_v11_boltzmann.py`, `benchmark_v10_vs_deltanet.py`, `benchmark_kneser_ney_control.py`, logs in `logs/v11_boltzmann.log`, `logs/v10_vs_deltanet_control.log`, and `logs/v10_kneser_ney_control.log`):

| Model | Paradigm / Training | Footprint | State RAM | Val-2KB BPB | **Val-12KB BPB** | **Val-12KB Top-1** | **CPU Single-Tok Decode** | `"boy named max."` Discourse Check |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Unpruned MKN-4 / MKN-5** | Exact Modified Kneser-Ney (float probs, closed-form counts) | `1,054.7 KB` / `1,988.3 KB` | `0 B` | **`1.370`** / `1.374` | **`1.285`** | `42.4%` / **`43.4%`** | **`72–213 µs/tok`** | Failed (`"max... one day, she saw... welcome, lily."`) |
| **v11 Tsetlin-LM (Full `int8`)** | **Zero Backprop / Zero Floats** (Boltzmann Q16, `38,259` cl.) | `6,115.7 KB` | **`16 B`** | `1.430` (`42.9%` T1) | **`1.286`** | **`42.7%`** (`60.1%` T3) | **`231 µs/tok` (`4,326 tok/s`)** | **Passed (`"max... he... his... himself"`)** |
| **v11 Tsetlin-LM (`1,024 KB int8`)** | **Zero Backprop / Zero Floats** (Mag-Pruned, `32,978` cl.) | `1,024.0 KB` | **`16 B`** | `1.452` (`41.9%` T1) | **`1.305`** | **`42.5%`** (`59.6%` T3) | **`239 µs/tok`** | **Passed** |
| **v11 Tsetlin-LM (`442.4 KB int8` + Recalib)** | **Zero Backprop / Zero Floats** (1-Ep Masked Recalib, `23,830` cl.) | `442.4 KB` | **`16 B`** | `1.504` (`42.8%` T1) | **`1.347`** | **`42.6%`** (`58.1%` T3) | **`259 µs/tok`** | **Passed** |
| **Pruned MKN-3 (`251.6 KB`)** | Count-pruned MKN-3 (re-normalized float backoff) | `251.6 KB` | `0 B` | `1.460` (`39.5%` T1) | **`1.360`** | `38.6%` | `133 µs/tok` | Failed (2-token horizon) |
| **v11 Tsetlin-LM (`251.4 KB int8` + Recalib)** | **Zero Backprop / Zero Floats** (1-Ep Masked Recalib, `15,142` cl.) | **`251.4 KB`** | **`16 B`** | `1.567` (`40.5%` T1) | **`1.416`** | **`40.6%`** (`56.3%` T3) | **`235 µs/tok` (`4,255 tok/s`)** | **Passed 4 sents** (`INT-K4` 100% male; greedy drifts sent 5) |
| **FP32 Gated-DeltaNet** (`266,202` params) | AdamW Backprop (`614k` toks) / FP32 | `1,039.9 KB` | `32.0 KB` | `1.603` (`33.3%` T1) | `1.443` | `36.5%` | `3,146 µs/tok` (`318 tok/s`) | Failed (`"max. she loved... his... he"`) |
| **Pruned MKN-4 / MKN-5 (`251.6 KB`)** | Count-pruned MKN-4 / MKN-5 (re-normalized float backoff) | `251.6 KB` | `0 B` | `1.593` / `1.648` | `1.470` / `1.504` | `40.6%` / `40.0%` | `70–74 µs/tok` | Failed (3–4 token horizon) |
| **Ternary-1.58b Gated-DeltaNet** (`266,202` params) | AdamW QAT (`614k` toks) / Ternary+FP | `139.4 KB` | `32.0 KB` | `1.648` (`32.6%` T1) | `1.494` | `34.7%` | `5,317 µs/tok` (`188 tok/s`) | Failed (`"max. she loved... her... he"`) |
| **v10 Tsetlin-LM (Full)** (`12,288` clauses) | Granmo Linear Tsetlin (`408k` toks) | `2,866.9 KB` | `16 B` | `1.756` (`33.1%` T1) | `1.585` | `34.7%` (`50.0%` T3) | `627 µs/tok` (`1,595 tok/s`) | Passed (`"max loved... his... he"`) |
| **v10 Tsetlin-LM (`\|W\|>=4` / `\|W\|>=6`)** | Granmo Linear Tsetlin | `442.7 KB` / `251.6 KB` | `16 B` | `1.802` / `1.846` | `1.626` / `1.677` | — | `627 µs/tok` | Passed |

- **v11 Breakthrough**: Replacing Granmo's linear `(T ± s)/(2T)` probability (which saturated via `tanh`) with pure-integer Q16 `EXP_LUT` Boltzmann Tsetlin feedback (`P_+(y) = 1 - p_y^Q16`, `P_-(v) = p_v^Q16`) closed v10's `0.300` BPB gap down to **`0.001` BPB of Unpruned MKN-4/5** (`1.286` vs `1.285`, while beating Unpruned MKN-4 on Top-1 `42.7%` vs `42.4%`).
- **Beating Backprop Neural LMs at 4.1× Smaller Footprint**: Even pruned and recalibrated strictly inside **`251.4 KB`** (`int8`), v11 reaches **`1.416` Val-12KB BPB / `40.6%` Top-1** — beating **`1,039.9 KB` FP32 Gated-DeltaNet** (`1.443`, `36.5%`), **Ternary-1.58b Gated-DeltaNet** (`1.494`, `34.7%`), and **`251.6 KB` Pruned MKN-4/5** (`1.470` / `1.504`) while running **13.4×–22.6× faster** on CPU (`235 µs/tok` vs `3,146–5,317 µs/tok`) with **`16 B`** of state RAM (2,048× less than DeltaNet).
- **Honest remaining gap**: At the exact `251.6 KB` byte cap, Pruned MKN-3 still edges v11 on raw BPB by `0.056` (`1.360` vs `1.416`, down 82% from v10's `0.317` gap), while v11 beats MKN-3 by `+2.0%` Top-1 (`40.6%` vs `38.6%`) and preserves cross-sentence discourse tracking; at `442.4 KB`, v11 (`1.347` BPB / `42.6%` Top-1) surpasses Pruned MKN-3 on both metrics.

## Highlight Output (v11 — Pure-Integer Boltzmann Log-Odds Tsetlin LM, 1.286 Val-12KB BPB)

```text
Exact Matched Split -> BPE-512 (2.97 B/tok) | Train: 606,002B (213,122 toks) | Val: 12,000B (4,036 toks) | Clauses: 38,259 | Prep: 34.5s
Ep 1/5 (step=12, L1=2) | Val-2KB: 1.597 (T1 38.0%, T3 49.1%, tau=128) | Val-12KB: 1.459 (T1 38.1%, T3 53.4%, tau=128) | nz=977,069 | w_echo=[252, 324, 216] |  72.1s
Ep 5/5 (step= 2, L1=0) | Val-2KB: 1.433 (T1 42.5%, T3 56.0%, tau=128) | Val-12KB: 1.287 (T1 42.7%, T3 60.0%, tau=128) | nz=1,984,931 | w_echo=[232, 202, 130] | 348.1s

Full int8 (bit-exact) @  6115.7 KB (38,259 clauses, 1,982,439 weights) | Val-2KB: 1.430 (T1 42.9%, T3 56.0%) | Val-12KB: 1.286 (T1 42.7%, T3 60.1%)
CPU Single-Token Pure-Int32 Decode Latency (Full int8, incl. state+echo): 231 us/tok (4,326.0 tok/s)

Mag-Pruned int8 @  251.6 KB (15,142 clauses,  41,661 weights, 241 us/tok) | Val-2KB: 1.603 (T1 37.3%, T3 51.5%) | Val-12KB: 1.477 (T1 38.1%, T3 53.2%)
  + 1-Ep Masked Int8 Recalib @  251.4 KB (15,142 clauses,  41,659 weights, 235 us/tok) | Val-2KB: 1.567 (T1 40.5%, T3 53.4%) | Val-12KB: 1.416 (T1 40.6%, T3 56.3%)
Mag-Pruned int8 @  442.7 KB (23,830 clauses,  84,961 weights, 216 us/tok) | Val-2KB: 1.520 (T1 41.6%, T3 53.6%) | Val-12KB: 1.376 (T1 41.2%, T3 56.8%)
  + 1-Ep Masked Int8 Recalib @  442.4 KB (23,830 clauses,  84,956 weights, 259 us/tok) | Val-2KB: 1.504 (T1 42.8%, T3 54.4%) | Val-12KB: 1.347 (T1 42.6%, T3 58.1%)
Mag-Pruned int8 @ 1024.0 KB (32,978 clauses, 258,878 weights, 239 us/tok) | Val-2KB: 1.452 (T1 41.9%, T3 56.3%) | Val-12KB: 1.305 (T1 42.5%, T3 59.6%)

Prompt 'once upon a time,'
  [GREEDY-FULL ] -> once upon a time, there was a little girl named lily. she loved to play outside in the park with her friends. one day, lily's mom asked her to help with the painting. they say they could go on an adventure. they put the rainbow. the end.
Prompt 'once upon a time, there was a little girl named lily.'
  [INT-K4-FULL ] -> once upon a time, there was a little girl named lily. she loved to play outside in the sunshine. one day, she saw a butterfly. she was so happy and proud of herself and they all had a great time playing together.
Prompt 'once upon a time, there was a little boy named max.'
  [GREEDY-FULL ] -> once upon a time, there was a little boy named max. max loved to play outside in the park. he was so happy and he was always happy and started to sing. he picked it up and put it on his trip. he felt so happy and proud of himself for being so helpful.
  [INT-K4-251KB] -> once upon a time, there was a little boy named max. max loved to play with his toys and he knew that he had a new toy car. he liked to flying. he liked the puppy. the perfecting. the ducky.

--- Direct Discourse State Votes (Learned by Pure-Integer Boltzmann Tsetlin) ---
  STATE[in_quote    ] -> BOOST: ' my'(+253), ' your'(+251), ' will'(+251), '?'(+249), '"'(+243), ' you'(+239) | SUPPRESS: '\n\n'(-254), ' her'(-252), ' his'(-216), ' said'(-210)
  STATE[female_subj ] -> BOOST: ' her'(+236), ' she'(+195), " lily's"(+152), ' what'(+144), '.'(+142), ' with'(+142) | SUPPRESS: ' upon'(-250), 'ith'(-242), '5'(-216), 'once'(-200)
  STATE[male_subj   ] -> BOOST: ' his'(+197), ' him'(+158), ' he'(+125), ' max'(+125), ' timmy'(+114), ' toy'(+114) | SUPPRESS: 'irl'(-219), ' upon'(-210), 'once'(-202), '2'(-182)
  STATE[plural_subj ] -> BOOST: ' their'(+249), ' together'(+229), ' they'(+164), ' them'(+145), ' fun'(+119), ' home'(+110) | SUPPRESS: ' named'(-129), 'hen'(-129), 'ause'(-120), ' fri'(-112)
```

## Highlight Output (v10 — 2-Layer Popcount-POS + BPE-512 Tsetlin LM, 1.756 True BPB)

```text
Loaded 620,000 chars from HuggingFace roneneldan/TinyStories
Device: cpu | Word-Boundary BPE-512 (2.97 B/tok) | Train: 606,002 chars (213,122 toks) | Val: exact v6-v9 12,000B (4,036 toks) | Popcount-POS: 24 clusters | Prep: 22.1s
Sample Layer-1 Unsupervised Popcount Clusters (zero labels, zero floats):
  POS[ 0 ~'.'      ]: ['.', ',', ' that', '!', ' but', ' when', '?', ' as', ' what', ' because']
  POS[ 1 ~' the'   ]: [' the', ' a', ' her', ' they', ' his', ' so', 'the', ' very', ' an', ' we']
  POS[ 2 ~' to'    ]: [' and', ' to', ' in', ' with', ' of', ' on', ' for', ' little', ' were', ' all']
  POS[ 4 ~' was'   ]: [' was', ' had', "'s", ' upon', ' saw', ' not', ' named', ' is', ' felt', ' can']
  POS[ 6 ~' he'    ]: [' he', ' she', ' lily', ' you', ' there', ' timmy', ' j', ' i', ' mommy', ' jo']

Phase1 Ep 1/4 | Tok-Top1:  25.9% | Tok-Top3:  35.6% | True BPB: 2.040 (tau=40, 711 toks/2048B) | w_echo=[124, 126, 127] |  99.5s
Phase1 Ep 2/4 | Tok-Top1:  29.3% | Tok-Top3:  41.1% | True BPB: 1.908 (tau=40, 711 toks/2048B) | w_echo=[123, 125, 123] | 190.1s
Phase1 Ep 3/4 | Tok-Top1:  31.8% | Tok-Top3:  44.6% | True BPB: 1.869 (tau=40, 711 toks/2048B) | w_echo=[126, 124, 127] | 276.7s
Phase1 Ep 4/4 | Tok-Top1:  32.5% | Tok-Top3:  42.8% | True BPB: 1.802 (tau=40, 711 toks/2048B) | w_echo=[127, 123, 126] | 360.8s
Phase2 FRZ 1/2 | Tok-Top1:  32.3% | Tok-Top3:  44.3% | True BPB: 1.821 (tau=50) | w_echo=[124, 127, 127] | 417.3s
Phase2 FRZ 2/2 | Tok-Top1:  33.1% | Tok-Top3:  44.7% | True BPB: 1.756 (tau=50) | w_echo=[125, 126, 127] | 473.5s

ESP32-S3 Footprint (12,284 active clauses, avg 2.6 lits, 16B state, 3B echo, 512B POS):
  Rules + BPE-512/POS tables:   89.8 KB
  Pruned |W|>=4 (sparse):      353.0 KB  (Total:  442.7 KB) -> Top-1:  32.9% | Top-3:  43.7% | True BPB: 1.802 (tau=50)
  Pruned |W|>=6 (sparse):      161.8 KB  (Total:  251.6 KB) -> Top-1:  32.1% | Top-3:  42.9% | True BPB: 1.846 (tau=50)

--- Pure Boolean 2-Layer Story Generation (Zero Floats, Zero Backprop) ---
Prompt 'one day,' [INT-K4] ->
  one day, timmy saw a bikey. he was scared and didn't know what to do. he liked to play with his friends. he had a big smile. he wanted to go home. timmy's mom.
Prompt 'once upon a time,' [INT-K4] ->
  once upon a time, there was a little girl named lily. she loved to play outside. she said, "no, i will not still!"

--- Direct Discourse State-to-Token Votes (Learned Purely by Tsetlin +-1) ---
  STATE[in_quote    ] -> BOOST: '?'(+54), ' you'(+50), '!'(+40), ' your'(+34), '"'(+31), ' my'(+30) | SUPPRESS: ' her'(-49), ' said'(-46), '\n\n'(-44), ' his'(-41)
  STATE[female_subj ] -> BOOST: ' her'(+24), ' she'(+9) | SUPPRESS: ' sam'(-29)
  STATE[male_subj   ] -> BOOST: ' his'(+22), ' he'(+6), ' him'(+3)
  STATE[plural_subj ] -> BOOST: ' their'(+37), ' together'(+24), ' they'(+18) | SUPPRESS: ' she'(-28), 'lily'(-25)

--- Top Layer-2 Popcount-POS Recurrent Rule ---
  [hits=6815, w=+64 -> '"'] IF POS[-1:~'.'] AND STATE[in_quote]
```

## Highlight Output (v9 — 120k TinyStories Parity, BPE-256, 1.911 True BPB)

```text
Prompt 'once upon a time, there was a little boy named max.'
  [GREEDY] -> once upon a time, there was a little boy named max. max loved to play and ran around the house.
Prompt 'once upon a time, there was a little girl named lily.'
  [INT-K4] -> once upon a time, there was a little girl named lily. she loved to play outside. she said, "i looked every day."
```

## Highlight Output (v5 — 6-Phrase Corpus, Quadratic Specificity Voting, 94.6% Val Acc)

```text
Epoch 4/8 | Val Acc:  94.6% | Avg Literals/Clause:  2.4 | Elapsed: 31.6s
Prompt 'pip runs' -> pip runs fast on the cardputer. the sun rosembehind s e b yiy liy imy hmy hmy hmy hmy hm
```

Full verbatim run logs for all eleven iterations and controls are saved in [`logs/`](logs/).

## Running Locally

```bash
pip install torch datasets
python3 tsetlin_lm_v5_quadratic.py        # 6-phrase byte-level corpus
python3 tsetlin_lm_v7_tinystories.py      # 120k TinyStories (byte-level coalesced TM)
python3 tsetlin_lm_v8_recurrent.py        # 120k TinyStories (byte-level recurrent state + story echo)
python3 tsetlin_lm_v9_syntactic.py        # 120k TinyStories (BPE-256 + unsupervised boolean POS + recurrent state)
python3 tsetlin_lm_v10_deep_pos.py        # 620k TinyStories (2-layer Popcount-POS + BPE-512 + direct W_state)
python3 tsetlin_lm_v11_boltzmann.py       # 620k TinyStories (pure-integer Q16 Boltzmann Tsetlin + masked int8 recalib)
python3 benchmark_v10_vs_deltanet.py      # Matched control: v10 vs ~266k Ternary & FP32 Gated-DeltaNet
python3 benchmark_kneser_ney_control.py   # Matched control: Modified Kneser-Ney 3/4/5/6-gram (unpruned & 251 KB pruned)
```
