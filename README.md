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
| **v10** | `tsetlin_lm_v10_deep_pos.py` | **2-Layer Popcount-POS (24 unsupervised 64-bit `bit_count()` grammar clusters)** + **Word-Boundary BPE-512 (`2.97 B/tok`)** + 2-/3-word POS frame clauses + direct 16-bit `W_state` discourse matrix + 3B story echo + pure-`int32` `predict_one_int` (`606k` strictly disjoint train) | 12,288 + 16 state | `33.1%` tok (`2.97 B/tok`) | `44.7%` tok | **`1.756`** (`tau=50`) | `2.6` | **`251.6 KB`** (`\|W\|>=6`, `1.846` BPB) / **`442.7 KB`** (`\|W\|>=4`, `1.802` BPB) | `473.5s` |

*(Reference exact n-gram ceilings on this exact `2,048`-byte val slice: byte unigram `4.237` BPB, byte 3-gram `2.180` BPB, byte 5-gram `2.463` BPB across 20,431 contexts.)*

## 3-Way Matched Control: Modified Kneser-Ney vs. ~266k Gated-DeltaNet vs. v10 Tsetlin-LM

Strictly apples-to-apples on the **exact same** 606,002-byte disjoint TinyStories train split, **exact same** lossless `WordBoundaryBPE-512` tokenizer (`2.97 B/tok`), and **exact same** held-out 12,000-byte validation slice (`Val-2KB` = 711 toks / 2,048 B; `Val-12KB` = 4,036 toks / 11,985 B), measured on the same CPU (`benchmark_v10_vs_deltanet.py`, `benchmark_kneser_ney_control.py`, logs in `logs/v10_vs_deltanet_control.log` and `logs/v10_kneser_ney_control.log`):

| Model | Paradigm / Training | Footprint | State RAM | Val-2KB BPB | **Val-12KB BPB** | **Val-12KB Top-1** | **CPU Single-Tok Decode** | `"boy named max."` Discourse Check |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Unpruned MKN-4 / MKN-5** | Exact Modified Kneser-Ney (float probs, closed-form counts) | `1,054.7 KB` / `1,988.3 KB` | `0 B` | **`1.370`** / `1.374` | **`1.285`** | **`42.4%`** / **`43.4%`** | **`72–213 µs/tok`** | Failed (`"max... one day, she saw... welcome, lily."`) |
| **Pruned MKN-3 (`251.6 KB`)** | Count-pruned MKN-3 (re-normalized float backoff) | `251.6 KB` | `0 B` | `1.460` (`39.5%` T1) | **`1.360`** | `38.6%` | `133 µs/tok` | Failed (2-token horizon) |
| **Pruned MKN-4 (`251.6 KB`)** | Count-pruned MKN-4 (re-normalized float backoff) | `251.6 KB` | `0 B` | `1.593` (`39.5%` T1) | `1.470` | `40.6%` | `70 µs/tok` | Failed (3-token horizon) |
| **Pruned MKN-5 (`251.6 KB`)** | Count-pruned MKN-5 (re-normalized float backoff) | `251.6 KB` | `0 B` | `1.648` (`38.4%` T1) | `1.504` | `40.0%` | `74 µs/tok` | Failed (4-token horizon) |
| **FP32 Gated-DeltaNet** (`266,202` params) | AdamW Backprop (`614k` toks) / FP32 | `1,039.9 KB` | `32.0 KB` | `1.603` (`33.3%` T1) | `1.443` | `36.5%` | `3,146 µs/tok` (`318 tok/s`) | Failed (`"max. she loved... his... he"`) |
| **Ternary-1.58b Gated-DeltaNet** (`266,202` params) | AdamW QAT (`614k` toks) / Ternary+FP | `139.4 KB` | `32.0 KB` | `1.648` (`32.6%` T1) | `1.494` | `34.7%` | `5,317 µs/tok` (`188 tok/s`) | Failed (`"max. she loved... her... he"`) |
| **v10 Tsetlin-LM (Full)** (`12,288` clauses) | **Zero Backprop / Zero Floats** (`408k` toks) | `2,866.9 KB` | **`16 B`** | `1.756` (`33.1%` T1) | `1.585` | `34.7%` (`50.0%` T3) | **`627 µs/tok` (`1,595 tok/s`)** | **Passed (`"max loved... his... he"`)** |
| **v10 Tsetlin-LM (`\|W\|>=4`)** | **Zero Backprop / Zero Floats** | `442.7 KB` | **`16 B`** | `1.802` | `1.626` | — | **`627 µs/tok`** | **Passed** |
| **v10 Tsetlin-LM (`\|W\|>=6`)** | **Zero Backprop / Zero Floats** | **`251.6 KB`** | **`16 B`** | `1.846` | `1.677` | — | **`627 µs/tok`** | **Passed** |

- **Honest BPB takeaway**: On this narrow 606k TinyStories template domain, closed-form **Modified Kneser-Ney** wins raw BPB outright (`1.285` unpruned; `1.360` for MKN-3 pruned to `251.6 KB`), beating *both* the 266k Gated-DeltaNets (`1.443` FP32 / `1.494` Ternary) and v10 (`1.585` full / `1.677` at `251.6 KB`). Two concrete reasons account for v10's `0.225–0.317` BPB gap vs MKN: (1) Granmo's linear `(T ± s)/(2T)` threshold equilibrates to bounded `tanh(log-odds)` rather than exact `log P`, compressing high-confidence probabilities, and (2) stochastic `±1` updates add variance vs exact count tables.
- **Where v10 stands out**: Ties 266k Ternary-1.58b Gated-DeltaNet on full `Val-12KB` Top-1 (`34.7%` vs `34.7%`) with **zero floats and zero backpropagation**, runs **5.0×–8.5× faster** per token on CPU than Gated-DeltaNet (`627 µs/tok` incl. state + echo vs `3,146–5,317 µs/tok`), uses **2,048× less state RAM** (`16 B` vs `32.0 KB`), and is the **only model in the table** to maintain cross-sentence pronoun/entity consistency on `"boy named max."` (where stateless MKN-5 flips to `"one day, she saw... welcome, lily."` and both DeltaNets flip to `"she loved..."`).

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

Full verbatim run logs for all ten iterations are saved in [`logs/`](logs/).

## Running Locally

```bash
pip install torch datasets
python3 tsetlin_lm_v5_quadratic.py        # 6-phrase byte-level corpus
python3 tsetlin_lm_v7_tinystories.py      # 120k TinyStories (byte-level coalesced TM)
python3 tsetlin_lm_v8_recurrent.py        # 120k TinyStories (byte-level recurrent state + story echo)
python3 tsetlin_lm_v9_syntactic.py        # 120k TinyStories (BPE-256 + unsupervised boolean POS + recurrent state)
python3 tsetlin_lm_v10_deep_pos.py        # 620k TinyStories (2-layer Popcount-POS + BPE-512 + direct W_state)
python3 benchmark_v10_vs_deltanet.py      # Matched control: v10 vs ~266k Ternary & FP32 Gated-DeltaNet
python3 benchmark_kneser_ney_control.py   # Matched control: Modified Kneser-Ney 3/4/5/6-gram (unpruned & 251 KB pruned)
```
