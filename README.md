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
| **v11** | `tsetlin_lm_v11_boltzmann.py` | **Pure-Integer Q16 `EXP_LUT` Boltzmann Tsetlin feedback** (eliminates Granmo `tanh` distortion) + `O(1)` anchored boolean dispatch (`38,259` clauses across 14 tiers) + integer L1 shrinkage + magnitude-first `int8` pruning & 1-epoch pure-integer masked recalibration (`606k` strictly disjoint train) | 38,259 + 16 state | **`42.9%`** (2KB) / **`42.7%`** (12KB) | `60.1%` (12KB) | **`1.430`** (2KB) / **`1.286`** (12KB) | `2.8` | `251.4 KB` (`1.416` 12KB) / `442.4 KB` (`1.347` 12KB) / `1,024.0 KB` (`1.305` 12KB) | `348.1s` (5 ep) |
| **v12** | `tsetlin_lm_v12_unsupervised_latches.py` | **100% Unsupervised `16 B` State (ZERO hand-coded word lists!)**: auto-discovered structural parity (`"` at 99% even stories) + 13 long-range `[5..44]` Popcount discourse/topic latches + 5-channel POS-role/rare-entity story recall + **Native Compact `251.6 KB` training** (2-ep masked recalib) | 38,259 (full) / 8,879 (251KB) | `42.5%` (full) / **`41.2%`** (251KB) | **`60.3%`** (full) / `58.3%` (251KB) | `1.296` (full) / **`1.333`** (**251.6 KB**!) | `2.8` | **`251.6 KB`** (**`1.333`** 12KB, beats MKN-3!) / `442.7 KB` (`1.348`) / `1,024.0 KB` (`1.313`) | `356.1s` (full) / `281.9s` + recalib (251KB) |

*(Reference exact n-gram ceilings on this exact `2,048`-byte val slice: byte unigram `4.237` BPB, byte 3-gram `2.180` BPB, byte 5-gram `2.463` BPB across 20,431 contexts.)*

## 3-Way Matched Control: Modified Kneser-Ney vs. ~266k Gated-DeltaNet vs. v10 / v11 / v12 Tsetlin-LM

Strictly apples-to-apples on the **exact same** 606,002-byte disjoint TinyStories train split (`213,122` unique BPE-512 tokens), **exact same** lossless `WordBoundaryBPE-512` tokenizer (`2.97 B/tok`), and **exact same** held-out 12,000-byte validation slice (`Val-2KB` = 711 toks / 2,048 B; `Val-12KB` = 4,036 toks / 11,985 B), measured on the same CPU (`tsetlin_lm_v12_unsupervised_latches.py`, `tsetlin_lm_v11_boltzmann.py`, `benchmark_v10_vs_deltanet.py`, `benchmark_kneser_ney_control.py`, logs in `logs/`):

| Model | Paradigm / State | Footprint | State RAM | Val-2KB BPB | **Val-12KB BPB** | **Val-12KB Top-1** | **CPU Single-Tok Decode** | `"boy named max."` Discourse Check |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Unpruned MKN-4 / MKN-5** | Exact Modified Kneser-Ney (float probs, closed-form counts) | `1,054.7 KB` / `1,988.3 KB` | `0 B` | **`1.370`** / `1.374` | **`1.285`** | `42.4%` / **`43.4%`** | **`72–213 µs/tok`** | Failed (`"max... one day, she saw... welcome, lily."`) |
| **v11 Tsetlin-LM (Full `int8`)** | Boltzmann Q16 / hand-coded 16b state (`38,259` cl.) | `6,115.7 KB` | `16 B` | `1.430` (`42.9%` T1) | **`1.286`** | **`42.7%`** (`60.1%` T3) | `231 µs/tok` (`4,326 tok/s`) | **Passed (`"max... he... his... himself"`)** |
| **v12 Tsetlin-LM (Full `int8`)** | **Boltzmann Q16 / ZERO-heuristic 16b latches** (`38,259` cl.) | `6,210.9 KB` | **`16 B`** | `1.459` (`41.2%` T1) | **`1.296`** | **`42.5%`** (**`60.3%`** T3) | **`217 µs/tok` (`4,608 tok/s`)** | **Passed 6 sents** (`max/his/him/he` + `"they"` on `"lily and max"`) |
| **v12 Tsetlin-LM (`1,024 KB int8`)** | **ZERO-heuristic 16b latches** (`33,065` cl.) | `1,024.0 KB` | **`16 B`** | `1.479` (`41.1%` T1) | **`1.313`** | `42.3%` (`59.6%` T3) | **`189 µs/tok` (`5,291 tok/s`)** | **Passed** |
| **v12 Native Compact (`251.6 KB int8`)** | **ZERO-heuristic 16b latches + 2-Ep Recalib** (`8,879` cl.) | **`251.6 KB`** | **`16 B`** | `1.512` (`40.9%` T1) | **`1.333`** | **`41.2%`** (`58.3%` T3) | **`256 µs/tok` (`3,906 tok/s`)** | **Passed** (`max/his/he` 100% male + clean quotes) |
| **v12 Tsetlin-LM (`442.7 KB int8`)** | **ZERO-heuristic 16b latches + 1-Ep Recalib** (`24,316` cl.) | `442.7 KB` | **`16 B`** | `1.514` (`41.5%` T1) | `1.348` | `42.0%` (`58.2%` T3) | `235 µs/tok` | **Passed** |
| **Pruned MKN-3 (`251.6 KB`)** | Count-pruned MKN-3 (re-normalized float backoff) | `251.6 KB` | `0 B` | `1.460` (`39.5%` T1) | `1.360` | `38.6%` | `133 µs/tok` | Failed (2-token horizon) |
| **v11 Tsetlin-LM (`251.4 KB int8`)** | Post-hoc pruned from 6.1 MB / hand-coded state | `251.4 KB` | `16 B` | `1.567` (`40.5%` T1) | `1.416` | `40.6%` (`56.3%` T3) | `235 µs/tok` | Passed 4 sents |
| **FP32 Gated-DeltaNet** (`266,202` params) | AdamW Backprop (`614k` tok steps) / FP32 | `1,039.9 KB` | `32.0 KB` | `1.603` (`33.3%` T1) | `1.443` | `36.5%` | `3,146 µs/tok` (`318 tok/s`) | Failed (`"max. she loved... his... he"`) |
| **Pruned MKN-4 / MKN-5 (`251.6 KB`)** | Count-pruned MKN-4 / MKN-5 (re-normalized float backoff) | `251.6 KB` | `0 B` | `1.593` / `1.648` | `1.470` / `1.504` | `40.6%` / `40.0%` | `70–74 µs/tok` | Failed (3–4 token horizon) |
| **Ternary-1.58b Gated-DeltaNet** (`266,202` params) | AdamW QAT (`614k` tok steps) / Ternary+FP | `139.4 KB` | `32.0 KB` | `1.648` (`32.6%` T1) | `1.494` | `34.7%` | `5,317 µs/tok` (`188 tok/s`) | Failed (`"max. she loved... her... he"`) |
| **v10 Tsetlin-LM (Full / `251.6 KB`)** | Granmo Linear Tsetlin (`408k` tok steps) | `2,866.9 KB` / `251.6 KB` | `16 B` | `1.756` / `1.846` | `1.585` / `1.677` | `34.7%` / — | `627 µs/tok` | Passed |

- **v12 Clean Sweep at `251.6 KB` (Zero Hand-Coded Word Lists)**: Deleting every hand-coded English dictionary from `TokenDiscourseState` and replacing it with 100% unsupervised structural parity (`"`, 99% even-story rate) + 13 long-range `[5..44]` Popcount discourse/topic latches (`16 B` SRAM + `512 B` lookup table strictly billed to the byte cap), trained natively for the compact budget (`8,879` clauses, `62,401 W + 1,913 W_st`), reaches **`1.333` Val-12KB BPB / `41.2%` Top-1** — decisively beating **Pruned MKN-3 (`1.360`, `38.6%` T1)** by **`0.027` BPB / `+2.6%` Top-1**, beating **Pruned MKN-4/5 (`1.470` / `1.504`)**, and crushing **`1,039.9 KB` FP32 Gated-DeltaNet (`1.443`, `36.5%` T1)** by **`0.110` BPB** at **4.1× smaller footprint**, **12.3× faster CPU decode**, and **2,048× less state RAM** (`16 B` vs `32.0 KB`).
- **Full-Scale Parity Without Heuristics**: Full bit-exact `int8` v12 (`16 B` SRAM, zero word lists) hits **`1.296` Val-12KB BPB** (`42.5%` Top-1, **`60.3%` Top-3**, `217 µs/tok`) — within `0.010` BPB of hand-coded v11 (`1.286`) and `0.011` BPB of Unpruned MKN-4/5 (`1.285`), while fixing `"lily and max went to the park."` to stay plural (`"they saw..."`).

## v13 Reasoning & Variable-Binding Probes (Walls 2 & 3 — `v13_reasoning_binding_probe.py`)

Testing whether pure-boolean/pure-integer Tsetlin-LMs (zero floats, zero backprop, zero hardcoded bracket ASCII or English stop words) can overcome **Algorithmic Depth (Wall 2)** and **Arbitrary One-Off Variable Binding (Wall 3)** against matched ~220k–240k FP32 neural controls (`GatedDeltaNetLM` and sinusoidal-position `TinyTransformerLM`), saved verbatim in [`logs/v13_reasoning_binding.log`](logs/v13_reasoning_binding.log):

### Probe 1 — Dyck-2 Nested Brackets Depth Extrapolation (Train `D <= 5` → Test `D = 5..8`, `4,800` closers / `2,999` deep mixed `D >= 3`)
Unsupervised causal prefix-dominance + balance discovery auto-isolated `[('(', ')'), ('[', ']')]` with zero hardcoded ASCII, driving a 32-byte pure-integer push/pop stack register:

| Model | Closer Type Valid (`)` vs `]`) | Deep Ambiguous (`D >= 3`, mixed) | Raw 6-Way Argmax |
| :--- | :---: | :---: | :---: |
| Vanilla v12 (1-bit parity, no stack) | `83.6%` | `86.8%` | `46.0%` |
| FP32 Causal Transformer (`234k`, sinusoidal pos, 450 steps) | `81.6%` | `80.5%` | `65.2%` |
| FP32 Gated-DeltaNet (`221k`, backprop) | `88.7%` | `90.9%` | `74.8%` |
| **v13 Tsetlin + Auto-Stack (`32 B` SRAM)** | **`100.0%`** | **`100.0%`** | **`76.6%`** |

### Probe 2 & Probe 3 — Arbitrary Variable Binding (1-Hop) & 2-Hop Transitive Deduction (`Val-Seen` Novel Pairs vs. `Val-OOD` 100% Unseen Entities)
Positional-anchor pure-integer Pointer Clauses (`W_ptr`) routed dynamically via either **1024-bit Holographic Bipolar XOR Superposition (`HDC-WM`)** or **~256 B Exact Content-Addressable Pointer Ring (`CAM-WM`)**, with 50% tail-clause dropout during training and open-vocab seen-token softmax:

| Model | Probe 2: 1-Hop Seen | Probe 2: **1-Hop OOD** | Probe 3A: 2-Hop Direct (Seen / OOD) | Probe 3B: 2-Hop `<thought>` Seen | Probe 3B: **2-Hop `<thought>` OOD** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Vanilla v12 (no working memory) | `5.5%` | `0.0%` | — | `10.5%` | `0.0%` |
| FP32 Gated-DeltaNet (`229k`, SFT 180 steps) | `2.0%` | `0.0%` | `8.0%` / `0.0%` | `19.0%` | `0.0%` |
| FP32 Causal Transformer (`241k`, SFT 600 steps) | `19.5%` | `0.0%` | `33.5%` / `0.0%` | `28.5%` | `0.0%` |
| **v13 Tsetlin + 1024b HDC XOR-WM** | **`84.0%`** | **`36.5%`** | — | **`57.0%`** | **`59.0%`** |
| **v13 Tsetlin + Exact CAM-WM (`~256 B` SRAM)** | **`100.0%`** | **`100.0%`** | `5.5%` / `0.0%` | **`100.0%`** | **`100.0%`** |

```text
Sample Autonomous 2-Hop <thought> Traces on 100% Unseen Entities (v13 CAM-WM, ZERO Floats):
  Prompt: mira has the jade mask . torin has the rust wand . vey has the amber lamp . keln has the sage ring . the glass door needs the rust wand . the brass door needs the jade mask . who opens the brass door ?
    -> Rollout: <thought> jade mask -> mira </thought> mira   [True answer: mira]
  Prompt: orin has the opal coin . syla has the rust wand . mira has the jade mask . lyra has the ruby ring . the glass door needs the jade mask . the brass door needs the rust wand . who opens the brass door ?
    -> Rollout: <thought> rust wand -> syla </thought> syla   [True answer: syla]
```

- **Depth vs. Scratchpad Confirmed**: Direct 1-step 2-hop (`[3A]`) collapses to `5.5% / 0.0%` even with 100%-accurate 1-hop `CAM-WM`, proving Depth-2 boolean logic cannot compose 2 hops in one forward pass — while horizontal `<thought>` steps (`[3B]`) turn the shallow boolean engine into a multi-step state machine hitting **`100.0%` Val-Seen / `100.0%` Val-OOD** (and `59.0%` OOD for noisy 1024-bit holographic XOR superposition).

## v14 Wall-1 Probe: Open-Domain Data-Scaling & Semantic Diversity Crossover (WikiText-2, BPE-1024)

Strictly apples-to-apples on real mixed-case open-domain Wikipedia prose (`Salesforce/wikitext` `wikitext-2-raw-v1`, **`10.9 MB` train / `76,616` unique word types / `4,085,904` lossless `WordBoundaryBPE-1024` tokens** via `wt2_bpe1024.py`), evaluated on the exact same held-out **`Val-100KB` (`100,000` bytes = `38,109` tokens)** across three data scales (`1.0 MB → 4.0 MB → 10.9 MB Full`). Pure-integer Tsetlin training and bit-exact `int8` sparse inference are accelerated by the zero-float pure-C99 kernel [`tsetlin_v14_kernel.c`](tsetlin_v14_kernel.c) (`gcc -O3 -march=native`), with verbatim logs in [`logs/v14_*.log`](logs/):

### Matched `4.0 MB` Budget Scaling Curve (`Val-100KB` True Lossless BPB)

| Train Data Scale | `4.0 MB` MKN-4 | **`3.88 MB` FP32 `CleanGPT` (`1.02M` params)** | **`4.0 MB int8` `v12_flat` Tsetlin** | **`4.0 MB int8` `v14_semantic` Tsetlin** | Full Unpruned `int8` Tsetlin (`v12` / `v14`) | Unpruned MKN-4 Ceiling |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1.0 MB`** (`374k` toks) | `2.349` (`22.9%` T1) | `2.278` (`18.6%` T1) | `2.238` (`26.0%` T1) | **`2.219`** (`26.7%` T1) | `2.240` / `2.221` | `2.138` (`5.17 MB`) |
| **`4.0 MB`** (`1.50M` toks) | `2.060` (`27.8%` T1) | `2.165` (`20.5%` T1) | **`2.014`** (`30.1%` T1) | **`2.014`** (`30.5%` T1) | `2.007` / `2.000` | `1.895` (`15.39 MB`) |
| **`10.9 MB`** (`4.09M` toks) | `2.068` (`28.8%` T1) *(stalled)* | **`1.912`** (`28.1%` T1, `43.8%` T3) *(crossed over)* | `1.944` (**`32.6%` T1**, `47.7%` T3) | `1.959` (**`32.7%` T1**, **`47.8%` T3**) | `1.924` / `1.929` | `1.782` (`32.37 MB`) |

### Full `10.9 MB` WikiText-2 Breakdown (`2.0 MB` / `4.0 MB` Budgets & Bare-CPU Single-Token Latency)

| Model (`10.9 MB Full` Train, Matched `~2.7–3.0` Ep) | Footprint | Val-100KB BPB | Top-1 | Top-3 | Single-Tok CPU Decode | Speedup vs. `CleanGPT` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `CleanGPT` (`1.02M` params, 4L/4H, `7,200` steps) | `3.88 MB` FP32 (`0.97 MB` int8) | **`1.912`** | `28.1%` | `43.8%` | `4,903 µs/tok` (`204 tok/s`) | `1×` |
| **`v12_flat` Tsetlin (`4.0 MB` + 1-Ep Recalib)** | **`4.00 MB` (`4,096 KB`) int8** | `1.944` | `32.6%` | `47.7%` | **`5.8 µs/tok` (`173,207 tok/s`)** | **`845×`** |
| **`v14_semantic` Tsetlin (`4.0 MB` + 1-Ep Recalib)** | **`4.00 MB` (`4,096 KB`) int8** | `1.959` | **`32.7%`** | **`47.8%`** | **`6.4 µs/tok` (`155,759 tok/s`)** | **`766×`** |
| **`v12_flat` Tsetlin (`2.0 MB` + 1-Ep Recalib)** | **`2.00 MB` (`2,048 KB`) int8** | `1.975` | `32.2%` | `47.0%` | **`4.7 µs/tok` (`212,372 tok/s`)** | **`1,043×`** |
| Pruned MKN-4 (`4.0 MB` / `2.0 MB`) | `4.00 MB` / `2.00 MB` float | `2.068` / `2.388` | `28.8%` / `26.1%` | `42.6%` / `38.1%` | `146 µs` / `112 µs` | `34×–44×` |

- **Beyond N-Gram Memorization**: At a fixed `4.0 MB` cap, exact Modified Kneser-Ney stalls (`2.060 → 2.068 BPB`), while pure-integer Tsetlin-LM keeps scaling (`2.238 → 2.014 → 1.944 BPB`, beating `4.0 MB` MKN-4 by `-0.124 BPB` and `+3.8%` Top-1, and even beating `4.0 MB` MKN-4 at `2.0 MB`).
- **Empirical Neural Scaling Crossover (`~10 MB`)**: Up through `4.0 MB`, Tsetlin leads `CleanGPT` (`2.014` vs. `2.165 BPB`). At `10.9 MB` (matched `~2.7–3.0` epochs), continuous `CleanGPT` crosses past on BPB (`1.912` vs. `1.944`, `-0.032 BPB`), while Tsetlin holds **`+4.5%` Top-1 (`32.6%` vs. `28.1%`)** and **`845×` bare-CPU decode speed (`173k` vs. `204 tok/s`)**.
- **Wall-1 Subword Bottleneck**: `v14_semantic` improved `1.0 MB` BPB (`2.219` vs. `2.238`) and full `10.9 MB` Top-1/Top-3 (`32.9%` / `48.2%`), but at `V = 1,024` most tokens are short subword fragments (`'ent'`, `'ion'`, `'ary'`) rather than whole words, limiting unsupervised semantic clustering under a strict `4.0 MB` weight cap.

## v15 Wall-1A Breakthrough: Whole-Word Factorized Concept Bottleneck Tsetlin-LM (`V = 8,192`, WT2 `10.9 MB` → WT103 `50.0 MB`)

Breaks both the subword-fragmentation bottleneck and the vocabulary-scaling bottleneck in pure C99 integer logic ([`tsetlin_v15_factorized_kernel.c`](tsetlin_v15_factorized_kernel.c), [`tsetlin_lm_v15_factorized.py`](tsetlin_lm_v15_factorized.py), [`wt_bpe8192.py`](wt_bpe8192.py), controls in [`benchmark_v15_controls.py`](benchmark_v15_controls.py)) — **zero floats at inference, zero backpropagation, zero hardcoded English dictionaries**:

- **Exact 2-Level Chain-Rule Concept Factorization**: $P(w \mid x) = P_{\text{concept}}(c \mid x)\,P_{\text{word}}(m \mid c, x)$ over `V = 8,192` lossless Word-Boundary BPE (`5,456` whole words; `4.04 B/tok` on WT2, `3.96 B/tok` on WT103). Top-`24` ultra-frequent tokens form singleton hot-path classes (`M_c = 1`, `~30%` corpus coverage with zero Stage-2 ops), while the remaining `8,168` words are clustered into `232` balanced syntax+semantic concept classes (`M_c <= 52`, avg `35.2` words) via 256-bit pure-integer Popcount Hamming k-medoids.
- **`2 B/Weight` Sparse Compression (`+50%` Capacity/MB)**: Because both Stage 1 (`256` classes) and Stage 2 (`M_c <= 52` words/class) fit in a 1-byte `uint8` column index, every sparse `int8` weight costs only `2 B` (`uint8 col + int8 val`) instead of `3 B`, with genuine causal `V = 8,192` Top-6-class `O(1)` hash-table decoding (never peeking at `y_pos`).

### 1. WikiText-2 (`10.9 MB`, `2.70M` BPE-8192 toks → Exact Same `Val-100KB` = `100,000` Raw Bytes)

| Model (`logs/v15_wt2_8k.log`, `logs/v15_mkn_wt2_8k.log`) | Paradigm / Vocab | Exact Footprint | **Val-100KB BPB** (`nat96`) | Causal Top-1 / Top-3 | Bare CPU Decode |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Pruned `MKN-4` (`<=4.0 MB`) | Float Kneser-Ney (`BPE-8192`) | `4.00 MB` | `2.087` | `20.4%` / `31.5%` | `533.1 µs/tok` |
| `v14_flat` (`<=4.0 MB` int8) | Zero-Float Tsetlin (`BPE-1024`) | `4.00 MB` | `1.944` | `32.6%` / `47.7%` *(1K)* | `5.8 µs/tok` |
| Pruned `MKN-4` (`<=8.0 MB`) | Float Kneser-Ney (`BPE-8192`) | `6.77 MB` | `1.927` | `22.2%` / `34.3%` | `466.8 µs/tok` |
| `CleanGPT` (`1.02M` params, `7.2k` st) | AdamW Backprop / FP32 (`BPE-1024`) | `3.88 MB` | `1.912` | `28.1%` / `43.8%` *(1K)* | `4,903.0 µs/tok` |
| **`v15` (`<=4.0 MB` int8 + Recalib)** | **Zero-Float Concept Tsetlin (`BPE-8192`)** | **`4.00 MB`** | **`1.784`** (`1.784`) | **`26.01%` / `38.99%`** | **`10.32 µs/tok` (`96,892 tok/s`)** |
| Unpruned `MKN-4` | Float Kneser-Ney (`BPE-8192`) | `42.02 MB` | `1.772` | `25.3%` / `38.1%` | `868.4 µs/tok` |
| **`v15` (`<=8.0 MB` int8 + Recalib)** | **Zero-Float Concept Tsetlin (`BPE-8192`)** | **`8.00 MB`** | **`1.770`** (`1.770`) | **`25.96%` / `39.34%`** | **`12.46 µs/tok` (`80,287 tok/s`)** |
| **`v15` (Full int8)** | **Zero-Float Concept Tsetlin (`BPE-8192`)** | `40.80 MB` | **`1.761`** (`1.761`) | **`26.22%` / `39.15%`** | **`10.00 µs/tok` (`100,009 tok/s`)** |

### 2. WikiText-103 (`50.0 MB` Train, 5× Scale → Exact Same `Val-100KB` = `100,000` Raw Bytes)

| Model (`logs/v15_wt103_50m_*.log`, `logs/v15_tf_wt103_4mb.log`) | Training Budget (CPU) | Exact Footprint | **Val-100KB BPB** (`Cls + Wrd`) | Causal Top-1 / Top-3 | Bare CPU Decode |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `CleanGPT` (`1.02M` params, `7.2k` st) | `11.06M` toks (`18.9 min`, 2 cores) | `3.88 MB` | `1.820` | `30.6%` / `46.1%` *(1K)* | `5,328.2 µs/tok` (`188 tok/s`) |
| **`v15` (`<=4.0 MB` int8 + Recalib)** | **`50.5M` toks (`8.0 min`, 1 core)** | **`4.00 MB`** | **`1.668`** (`1.165 + 0.502`, `nat96=1.668`) | **`28.42%` / `41.97%`** *(8K)* | **`9.74 µs/tok` (`102,655 tok/s`)** |
| **`v15` (`<=8.0 MB` int8 + Recalib)** | `50.5M` toks (`8.0 min`, 1 core) | **`8.00 MB`** | **`1.623`** (`1.135 + 0.488`, `nat96=1.623`) | **`29.47%` / `43.43%`** *(8K)* | **`11.70 µs/tok` (`85,485 tok/s`)** |
| **`v15` (`<=16.0 MB` int8 + Recalib)** | `50.5M` toks (`8.0 min`, 1 core) | **`16.00 MB`** | **`1.600`** (`1.118 + 0.483`) | **`29.99%` / `43.97%`** *(8K)* | **`14.07 µs/tok` (`71,069 tok/s`)** |
| **`v15` (Full int8)** | `50.5M` toks (`8.0 min`, 1 core) | `105.23 MB` | **`1.579`** (`1.102 + 0.477`) | **`30.20%` / `44.30%`** *(8K)* | **`11.35 µs/tok` (`88,100 tok/s`)** |

```text
Sample Auto-Discovered Whole-Word Concept Classes on 50 MB WikiText-103 (Zero Supervision):
  Class 106 (52 words): 'May', 'September', 'August', 'June', 'October', 'July', 'April', 'November'
  Class 206 (52 words): '@.@', '@,@', '000', 'million', 'total', 'feet', 'miles', '200'
  Class 195 (52 words): 'were', 'have', 'would', 'can', 'could', 'will', 'might', 'appear'
  Class 190 (23 words): 'their', 'other', 'all', 'some', 'both', 'many', 'several', 'these'
  Class 233 (52 words): 'ated', 'ted', 'ized', 'ised', 'led', 'ered', 'ged', 'ited'

Sample Zero-Float Bit-Exact Generation (WT2 Full int8, 100k tok/s):
  ' The album was released' -> The album was released in the United States on May 2 , 2003 . It was released on May 27 .
```

- **Architectural Win, Not Just Tokenizer Compression**: On identical `BPE-8192` WT2, flat `4.0 MB` `MKN-4` *degraded* to `2.087 BPB` from combinatorial explosion, whereas `4.0 MB` `v15` hit **`1.784 BPB`** (`-0.303 BPB`), and `8.0 MB` `v15` (`1.770`) beat **`42.02 MB` Unpruned `MKN-4`** (`1.772`) on BPB, Top-1, and Top-3 at `5.25×` smaller footprint and `70×` faster decode.
- **Data Scaling to `50 MB` (`12.62M` Whole Words)**: Scaling 5× from `10.9 MB` to `50.0 MB` dropped `v15 @ 4.0 MB` another `-0.116 BPB` to **`1.668 BPB`** (`102,655 tok/s` = **`547×` faster per token / `~815×` faster per byte** than `3.88 MB` FP32 `CleanGPT`'s `1.820 BPB` at `7,200` steps), while training `50.5M` tokens in `8.0 min` on 1 CPU core (`~155k tok/s`).

## v16 4-Head Bitwise Popcount Sparse Attention (`tsetlin_v16_attention_kernel.c`, `tsetlin_lm_v16_attention.py`)

Replaces `v15`'s exact n-gram echo with **4-Head Pure-Integer Bitwise `POPCNT` Sparse Attention** over a `256`–`512` whole-word (`~1–2 KB`) causal window (**zero floats, zero backprop, zero hardcoded word lists**):
- **H0 (`Exact / Anchored Induction`)** & **H1 (`Fuzzy Bitwise Semantic Induction`)**: Normalized 128-bit `AND`-popcount Dice similarity across syntax & paragraph signatures (`"British" ↔ "German"`).
- **H2 (`Syntactic-Slot × Paragraph-Topic Q/K`)**: `Dice(q_next[t1], sig_syn[w]) + Dice(Q_doc, sig_doc[w]) + recency` via an unsupervised pure-integer PMI next-word query projection `q_next[V]` and rolling 16-content-word consensus query `Q_doc`.
- **H3 (`Rare-Entity Salience`)**: Long-range `512`-word rare-entity attention modulated by `Q_doc` & `Q_next`.
- Exact Q8 Boltzmann attention normalization (`sum = 256`) for Stage 1, peak-relative Q8 scaling (`hw[i]*255/hw[0]`) for Stage 2, learned context-gated head gains `W_gate[c1][4]`, and attention-pooled topic/concept state (`attn_cls`). All `412 KB` of binary signature & gate tables are strictly billed inside the `4 / 8 / 16 MB` budgets, and all 4 live `POPCNT` heads are timed inside `CLOCK_MONOTONIC`.

### 1. WikiText-2 (`10.9 MB`) & WikiText-103 (`50.0 MB`) — Exact Same `Val-100KB` (`100,000` Raw Bytes)

| Scale / Model (`logs/v16_wt2_8k.log`, `logs/v16_wt103_50m_*.log`) | Exact Footprint | **Val-100KB BPB** | **Causal `V=8,192` Top-1** | **Causal `V=8,192` Top-3** | Live `POPCNT` Attn + Decode |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **WT2** `v16` (`<=4.0 MB` incl. `412 KB` sigs) | `4.00 MB` | `1.785` (`nat96=1.785`) | **`27.51%`** (`+1.50%` vs v15) | **`40.02%`** (`+1.03%`) | `24.20 µs/tok` (`41,315 tok/s`) |
| **WT2** `v16` (`<=8.0 MB` incl. `412 KB` sigs) | `8.00 MB` | **`1.765`** *(beats 42MB MKN!)* | **`27.54%`** (`+1.58%` vs v15) | **`40.01%`** | `26.12 µs/tok` (`38,290 tok/s`) |
| **WT2** `v16` (Full int8) | `44.76 MB` | **`1.752`** (`-0.020` vs MKN) | **`27.98%`** (`+1.76%` vs v15) | **`40.61%`** (`+1.46%`) | `22.75 µs/tok` (`43,965 tok/s`) |
| **WT103 50MB** `v16` (`<=4.0 MB` incl. `412 KB` sigs) | `4.00 MB` | `1.687` (`-0.133` vs CleanGPT) | **`29.11%`** (`+0.69%` vs v15) | **`42.24%`** | `24.20 µs/tok` (`41,317 tok/s`) |
| **WT103 50MB** `v16` (`<=8.0 MB` incl. `412 KB` sigs) | `8.00 MB` | `1.628` | **`30.38%`** (`+0.91%` vs v15) | **`44.21%`** | `26.74 µs/tok` (`37,396 tok/s`) |
| **WT103 50MB** `v16` (`<=16.0 MB` incl. `412 KB` sigs) | `16.00 MB` | `1.604` | **`30.75%`** (`+0.76%` vs v15) | **`44.80%`** | `28.55 µs/tok` (`35,024 tok/s`) |
| **WT103 50MB** `v16` (Full int8) | `108.43 MB` | `1.587` (`Cls 1.111 + Wrd 0.476`) | **`31.24%`** (`+1.04%` vs v15) | **`45.17%`** (`+0.87%`) | `24.89 µs/tok` (`40,176 tok/s`) |

### 2. Zero-Exact-Match Semantic Retrieval Probe (Held-Out `Val-100KB`, `0.0%` Exact-2gram Recall)

| Train Scale | Recurring Tokens (Zero Exact Bigram Match) | H1 Fuzzy Ind R@8 | H2 `Q_next × Q_doc` R@8 | H3 Rare-Ent R@8 | **Heads 1–3 Union R@8** | **Direct Ablation Gain** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **WT2 (`10.9 MB`)** | `3,442` | `6.0%` | `21.1%` | `10.1%` | **`28.7%`** | **`-0.493 bits/tok`** (`8.720` vs `9.212`) |
| **WT103 (`50.0 MB`)** | `3,447` | **`8.4%`** | **`22.6%`** | `10.9%` | **`31.5%`** | **`-0.542 bits/tok`** (`7.818` vs `8.360`) |

```text
Sample Interpretable 4-Head POPCNT Attention Maps & Zero-Float Multi-Sentence Continuations:
  Prompt: '= Battle of Jutland = / The naval battle was fought between the British Grand Fleet and the German High Seas Fleet in May 1916 . During the engagement , the British'
    AttnMap (50MB): H0=['Grand':99%] | H1(FuzzyInd)=['High':92%] | H2=['Fleet':17%, 'battle':15%]
    [FULL GREEDY] ... Grand Fleet . During World War II , the German Grand Fleet ; the German flagship ... the fleet flagship of the German fleet .

  Prompt: '= Pacific Hurricane = / The tropical cyclone formed over warm waters in September 1998 and reached peak winds near the coast . As the storm moved north ,'
    AttnMap (WT2): H2=['reached':15%, 'moved':14%, 'September':14%, 'formed':14%]
    [FULL GREEDY] ... the coast of Africa on September 18 . The tropical storm formed over the coast , the storm reached its peak intensity with winds of 90 mph ( 140 km / h ) .
```

- **Generation Repetition Guardrail (Guardrail 2)**: Raising the `top_k > 1` generation-time `recency_pen` in `tsetlin_lm_v16_attention.py` strictly above the summed attention ceiling (`int(w_attn_wrd.sum()) + 96` vs. `48`, leaving eval BPB bit-exact untouched at `1.687 BPB / 40,463 tok/s`) eliminated consecutive prompt-salience adjective loops (`"German naval..."`) in `4 MB INT-K4` Wikipedia prose (`"...The naval battlecruiser was fought in May 1916..."`).

## v17 Unified Pure-Boolean Reasoning Engine (`v17_unified_qa_reasoning.py`)

Unifies `v15` whole-word Popcount-POS concepts, `v16` pure-integer bitwise `POPCNT` span-attention, and a dynamic in-context **Role-CAM + `<thought>`** pointer engine (**zero floats at inference, zero backpropagation, zero hardcoded English word lists, zero fixed `[-4..+4]` binding offsets**), saved verbatim in [`logs/v17_unified_qa.log`](logs/v17_unified_qa.log):

- **Unsupervised Structural Discovery (`POPCNTSpanAttentionCAM`)**: Auto-discovers sentence boundaries via sequence-initial right-neighbor alignment (`sent_sep='.'`), balanced appositive clause delimiters via within-sentence even parity (`appositive_parity=','`), single-occurrence workflow delimiters (`once_markers=['<eos>', '<thought>', '</thought>', '->', '?']`), 24 Popcount-POS clusters, and pure-integer sentence-IDF entity weights (automatically assigning max IDF to 100% unseen OOD words).
- **Zero-Shot OOD Dynamic Role Inheritance**: Replaces `v13`'s fixed `[-4..+4]` offsets with arbitrary-distance IDF + contiguous-pair + `POPCNT` syntactic Dice span retrieval (retaining tied top-2 spans for 2-hop joins and mid-phrase disambiguation for shared adjectives like `jade mask` vs. `jade ring`). Each candidate word receives a 120-bit dynamic in-context role signature purely from its surrounding seen POS slots `(pos[p-1], pos[p+1], pos[p-2], pos[p+2])` (separating `POS_OOD=24` from `POS_BND=25`) + unsupervised structural/appositive-parity flags, so 100% unseen OOD entities inherit exact syntactic roles across active voice, passive/inverted voice, and 22-token stacked distractors.
- **Open-Vocabulary Boltzmann Fixes & Guardrail 2**: Zeroing `probs_q16[unseen_vocab] = 0` eliminates spurious negative bleed from the non-zero tail of `EXP_LUT[767]`, OOD-target simulation during `fit()` forces `W_role` to strictly dominate seen-entity lexical priors (e.g., right after `</thought>`), and setting the `<thought>` recency penalty to `max(384, max_ptr + 128)` achieves **0 / 600 repetition loops**.

### Probe A — Variable-Distance Paraphrased 1-Hop Passage QA (Active/Passive + Relative Distractors)
*(Entity↔attribute distance `3–14` toks in Train / `Val-OOD` [avg `10.7–11.1`], extrapolated to **`20–21` toks** in `Val-OOD-Long`; 100% disjoint OOD people, items, places, and times.)*

| Model (`logs/v17_unified_qa.log`) | Paradigm / Memory | Val-Seen (`200`) | **Val-OOD (`200`)** | **Val-OOD-Long (`200`, 20–21 tok)** | Latency / Train Time |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Vanilla Tsetlin | Zero Floats / No WM | `1.0%` | `0.0%` | `0.0%` | `5.9s` |
| **`v13` Fixed-Offset CAM-WM** | **`[-4..+4]` exact offsets** | `28.0%` | `0.0%` | `0.0%` | `9.2s` |
| FP32 CleanGPT (`277k`, 550 st) | AdamW Backprop / SDPA | `1.5%` | `0.0%` | `0.0%` | `52.3s` |
| **`v17` Unified POPCNT-Attn + Role-CAM** | **Zero Backprop / Zero Floats** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`542 µs/tok`** (`16.7s`) |

### Probe B & C — Variable-Distance Paraphrased 2-Hop Multi-Hop QA (`<thought>` + Extreme Long Extrapolation)
*(Interleaved active/passive possession & door sentences; Hop1/Hop2 avg distance `10.1 / 10.5` toks in Train, extrapolated to **`20.7 / 20.9` toks (max `22`)** in `Val-OOD-Long`.)*

| Model (`logs/v17_unified_qa.log`) | Paradigm / Footprint | Val-Seen (`200`) | **Val-OOD (`200`)** | **Val-OOD-Long (`200`, up to 22 tok)** | `<thought>` Loops |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Vanilla Tsetlin (`<thought>`, no WM) | Zero Backprop / No WM | `6.0%` | `0.0%` | `0.0%` | — |
| **`v13` Fixed-Offset CAM-WM** | **`[-4..+4]` + `<thought>`** | `16.5%` | `0.0%` | `0.0%` | — |
| FP32 Gated-DeltaNet (`237k`, 160 st) | AdamW Backprop + `<thought>` | `4.5%` | `0.0%` | `0.0%` | — |
| FP32 CleanGPT (`277k`, 650 st) | AdamW Backprop + `<thought>` | `3.5%` | `0.0%` | `0.0%` | — |
| `v17` Unified Direct (**No `<thought>`**) | Depth-Wall control | — | `0.0%` | — | — |
| **`v17` Unified POPCNT + Role-CAM + `<thought>`** | **Zero Floats / `110.7 KB`** (`712 µs/tok`) | **`100.0%`** *(H1 `100%`)* | **`100.0%`** *(H1 `100%`)* | **`100.0%`** *(H1 `100%`)* | **`0 / 600`** |

```text
Sample Autonomous v17 Zero-Float 2-Hop <thought> Traces (100% Unseen OOD Entities + Distractors):
  [Val-OOD] ... the marble gate needs the onyx flute . the onyx flute , recovered from the broken arch before midnight , belongs to mira ... which person unseals the marble gate ?
    -> <thought> onyx flute -> mira </thought> mira   [True: onyx flute -> mira]

  [Val-OOD-Long (20-22 tok stacked distractors!)] ... the marble vault , standing beside the outer fort at daybreak after crossing the frozen pier by twilight , opens only with the jade scroll ... the jade scroll , found near the frozen pier by twilight after crossing the western cliff at daybreak , was entrusted to zera ... who unlocks the marble vault ?
    -> <thought> jade scroll -> zera </thought> zera   [True: jade scroll -> zera]
```

- *Neural Control Note*: Dedicated diagnostics (Xavier + LM/8× answer weighting, `4,000`-passage scaling, a `RoPE-GPT` relative-position control, and `v13`'s unmodified `TinyTransformerLM`) confirmed no training-loop bugs—at `700–900` multi-template active/passive variable-distance passages, ~250k Transformers sit on the induction-head saddle (needing far more data/steps to grok `Val-Seen`, and still scoring `0.0%` on untrained OOD token embeddings), highlighting `v17`'s sample efficiency and zero-shot OOD role transfer.

## v18 Unsupervised Latch-CAM Coreference & Double-Anaphora Reasoning (`v18_anaphora_coref_reasoning.py`)

Solves `v17`'s open cross-sentence anaphora frontier (**zero surface entity overlap** between the query entity and target fact sentence across intervening cross-gender / cross-animacy distractor sentences) by wiring `v12`-style unsupervised backward-PMI latches into a causal **Latch-Indexed Entity-Slot CAM (`64 B` SRAM)** ahead of `v17`'s `POPCNT` Span-Attention + 120-bit Dynamic Role-CAM + `<thought>` (**zero floats at inference, zero backpropagation, zero hardcoded English pronoun/gender/animacy lists**), saved verbatim in [`logs/v18_anaphora_coref.log`](logs/v18_anaphora_coref.log):

- **100% Unsupervised Pronoun & Latch Discovery (`LatchCorefSpanAttentionCAM`)**: Auto-isolates anaphors (`she, he, her, him, it`) via passage-initial absence (`S_0` rate `~0%`), standalone boundary-slot distribution (`>=85%`), and 64-bit `POPCNT` syntactic Dice overlap with high-IDF `S_0` entities. Merges case variants (`{she, her}`, `{he, him}`, `{it}`) using an exact pure-integer **2×2 Pearson Chi-Square + Zero-Contradiction Test** (preventing distinct pronoun classes from merging even across shared genre words), then selects strictly contrastive Chi-Square-weighted antecedent triggers (`0` false triggers across all latches).
- **Causal Latch-CAM (`64 B` SRAM)**: Streams completed sentences chronologically, resolving each anaphor from its active latch slot *before* updating slots with newly triggered subject entities — preserving older entities cleanly across intervening cross-gender and object distractor sentences while transferring 100% zero-shot to unseen OOD people, items, doors, places, and times.

```text
Auto-Discovered Unsupervised Coreference Latches on Probe B (ZERO Hardcoded Word Lists):
  auto-anaphors=['she', 'he', 'her', 'him', 'it']
    COREF_LATCH[0] anaphors=['she', 'her'] | triggers=['woman', 'girl', 'lady', 'sister', 'queen', 'kate', 'maiden'] (0 noise)
    COREF_LATCH[1] anaphors=['he', 'him']  | triggers=['man', 'boy', 'lord', 'king', 'brother', 'knight', 'frank', 'paul', 'dave'] (0 noise)
    COREF_LATCH[2] anaphors=['it']         | triggers=['inside', 'an', 'ancient', 'rare', 'was', 'carved', 'crafted', 'shaped', 'forged', 'talisman', ...] (0 noise)
```

### Probe A — 1-Hop Cross-Sentence Anaphora QA (Zero Surface Overlap + Intervening Cross-Gender Distractors)
*(Antecedent→pronoun gap `2.0` sents in `Val-OOD`, extrapolated to `3.0` sents + 20-token clauses in `Val-OOD-Long`; `200` eval items per split.)*

| Model (`logs/v18_anaphora_coref.log`) | Paradigm / Coreference | Val-Seen (`200`) | **Val-OOD (`200`)** | **Val-OOD-Long (`200`)** | Latency / Train Time |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `v13` Fixed-Offset CAM-WM (`[-4..+4]`) | Zero Floats / Fixed Offsets | `11.0%` | `0.0%` | `0.0%` | `11.6s` |
| `v17` POPCNT-Attn (**NO Coref Latch-CAM**) | Zero Floats / No Coref | `11.0%` | `0.0%` | `0.0%` | `15.8s` |
| `v18`-Ablation (**Naive Prev-Sent**, NO Latches) | Zero Floats / Recency Only | `18.5%` | `5.0%` | `0.0%` | `16.7s` |
| FP32 CleanGPT (`280k`, 550 st) | AdamW Backprop / SDPA | `2.5%` | `0.0%` | `0.0%` | `112.5s` |
| **`v18` Unified Unsup-Latch-CAM + POPCNT** | **Zero Backprop / Zero Floats** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`971 µs/tok`** (`17.4s`) |

### Probe B & C — 2-Hop Double-Anaphora Multi-Sentence QA (`"it"` + `"she/he/her/him"` + `<thought>`)
*(100% hard interleaved double-anaphora on every eval split: Hop 1 crosses object `"it"` across intervening person intros [`2.6–3.5` sent gap], Hop 2 crosses gender `"she/he/her/him"` across intervening distractors [`3.4–4.5` sent gap + 20-token clauses on `Val-OOD-Long`].)*

| Model (`logs/v18_anaphora_coref.log`) | Paradigm / Footprint | Val-Seen (`200`) | **Val-OOD (`200`)** | **Val-OOD-Long (`200`)** | `<thought>` Loops |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `v17` POPCNT-Attn (**NO Coref Latch-CAM**) | Zero Floats / No Coref | `12.5%` | `0.5%` | `1.5%` | — |
| `v18`-Ablation (**Naive Prev-Sent**, NO Latches) | Zero Floats / Recency Only | `8.5%` | `0.0%` | `0.0%` | — |
| FP32 CleanGPT (`280k`, 550 st, `<thought>`) | AdamW Backprop + `<thought>` | `17.5%` | `0.0%` | `0.0%` | — |
| `v18` Unified Direct (**No `<thought>`**) | Depth-Wall control | — | `0.0%` | — | — |
| **`v18` Unified Unsup-Latch-CAM + `<thought>`** | **Zero Floats / `131.0 KB` (`64 B` Latch-CAM)** (`846 µs/tok`) | **`100.0%`** *(H1 `100%`)* | **`100.0%`** *(H1 `100%`)* | **`100.0%`** *(H1 `100%`)* | **`0 / 600`** |

```text
Sample Autonomous v18 Zero-Float 2-Hop DOUBLE-ANAPHORA Trace (Val-OOD-Long, 100% Unseen Entities):
  [Val-OOD-Long #1] ... vey , the king from the salt marsh after crossing the broken arch at daybreak , rested before midnight . the onyx horn , an ancient charm from the western cliff after crossing the broken arch before midnight , was crafted since spring . zera , the sister ... . elara , the girl ... . the onyx horn , found near the broken arch before midnight after crossing the silver quay by twilight , was entrusted to him . it , found near the silver quay at daybreak after crossing the frozen pier before midnight , unlocks the basalt gate . she ... keeps the rust flute . who can open the basalt gate ?
    -> <thought> onyx horn -> vey </thought> vey   [True: onyx horn -> vey]
```

- *Honest Scope & Next Frontier (`v19`)*: Training includes natural single-type passages (`60%` single-type / `40%` hard interleaved on train; `100%` hard interleaved on all eval splits) so unsupervised backward PMI has genuine marginal contrast matching natural prose. Two open frontiers remain for `v19`: (1) **same-latch Winograd ambiguity** (two active same-gender entities disambiguated only by verb-selectional/causal semantics rather than discourse recency), and (2) porting unsupervised Latch-CAM coreference directly onto open-domain `TinyStories` / Wikipedia prose.

## v19 Multi-Hot Distributed Bit-Codes + Error-Driven Concept/Role Splitting (`tsetlin_v19_multihot_kernel.c`, `tsetlin_lm_v19_multihot.py`, `v19_winograd_multihot_coref.py`)

Replaces mutually exclusive 1-of-`N` concept/latch buckets with **sparse Multi-Hot Distributed Bit-Codes** paired with **Frozen Pass-1 Boltzmann Surprise Error-Driven Splitting** (**zero floats at inference, zero backpropagation, zero hardcoded English word lists, pronouns, or causal verbs**), validated across both open-domain Wikipedia scaling (**10.9 MB WT2 → 50.0 MB WT103**) and `v18`'s #1 open frontier (**Same-Latch Winograd Coreference**):

- **Multi-Hot Distributed Bit-Codes (`K = 8/256`, `64.0 KB` billed inside every byte budget)**: Every word receives 2 left-syntax bits (`0..63`), 2 right-syntax bits (`64..127`), and 4 unsupervised semantic-prototype bits (`128..255`), driving shift-normalized distributed banks (`W_mh1 >> 2`, `W_mh2 >> 2`) across `(t-1, t-2, t-3)` and a 128-bit rolling document state (`W_cls_st >> 1`, `W_wrd_st >> 1`).
- **Frozen Pass-1 Boltzmann Surprise Audit → Local Top-Down Credit Assignment**: Freezes Pass 1 (`int8`), measures exact pure-integer surprise via `LOG2_Q16_LUT`, recruits high-surprise cross-attribute bit-conjunctions (`b2&b1`, `b3&b1`) and context/4-gram splits (Track 1) or same-latch Winograd role-split triggers via integer 2×2 Pearson Chi-Square (Track 2), and trains Pass-2 residuals strictly on top of frozen Pass-1 logits, followed by 2-half annealed 1.0-epoch sparse recalibration.

### Track 1A — WikiText-2 (`10.9 MB`, `BPE-8192`, Exact Same `Val-100KB` = `100,000` Raw Bytes)

| Model (`logs/v19_wt2_8k.log`, `logs/v19_wt2_8k_budgets.log`) | Exact Footprint | **Val-100KB BPB** (`nat96`) | `Cls + Wrd` | Causal `V=8K` T1 / T3 | Bare CPU Decode |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `v15` (`<= 4.0 MB` int8) | `4.00 MB` | `1.784` (`1.784`) | `1.250 + 0.534` | `26.01%` / `38.99%` | `10.32 µs/tok` |
| `v16` (`<= 4.0 MB` int8, POPCNT Attn) | `4.00 MB` | `1.785` (`1.785`) | — | **`27.51%`** / **`40.02%`** | `24.20 µs/tok` |
| **`v19` (`<= 4.0 MB` int8, incl. `64 KB` MH)** | **`4.00 MB`** | **`1.766`** (`1.767`) | **`1.243 + 0.523`** | `25.90%` / `39.14%` | `19.67 µs/tok` (`50.8k/s`) |
| Unpruned `MKN-4` | `42.02 MB` | `1.772` | — | `25.3%` / `38.1%` | `868.4 µs/tok` |
| `v15` (`<= 8.0 MB` int8) | `8.00 MB` | `1.770` (`1.770`) | `1.241 + 0.529` | `25.96%` / `39.34%` | `12.46 µs/tok` |
| `v16` (`<= 8.0 MB` int8) | `8.00 MB` | `1.765` | — | **`27.54%`** / **`40.01%`** | `26.12 µs/tok` |
| **`v19` (`<= 8.0 MB` int8, incl. `64 KB` MH)** | **`8.00 MB`** | **`1.751`** (`1.758`) | **`1.239 + 0.512`** | `25.61%` / `38.97%` | `23.96 µs/tok` (`41.7k/s`) |
| `v15` Full `int8` / `v16` Full `int8` | `40.80 MB` / `44.76 MB` | `1.761` / `1.752` | `1.232 + 0.529` | `26.22%` / **`27.98%`** | `10.00` / `22.75 µs/tok` |
| **`v19` Pass-1 Full `int8` (Multi-Hot only)** | `53.02 MB` | **`1.737`** (`1.746`) | `1.232 + 0.505` | `25.90%` / `39.50%` | `15.66 µs/tok` (`63.9k/s`) |
| **`v19` Pass-1+2 Full `int8` (+ Error Splits)** | `66.55 MB` | **`1.725`** (`1.733`) | **`1.223 + 0.503`** | `26.28%` / `39.72%` | `19.13 µs/tok` (`52.3k/s`) |

### Track 1B — WikiText-103 (`50.0 MB`, `BPE-8192`, Exact Same `Val-100KB` = `100,000` Raw Bytes)

| Model (`logs/v19_wt103_50m_*.log`) | Exact Footprint | **Val-100KB BPB** (`nat96`) | `Cls + Wrd` | Causal `V=8K` T1 / T3 | Bare CPU Decode |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `CleanGPT` (`1.02M` params, `7.2k` st) | `3.88 MB` FP32 | `1.820` | — | `30.6%` / `46.1%` *(1K)* | `5,328.2 µs/tok` (`188/s`) |
| `v15` (`<= 4.0 MB` int8) / `v16` (`<= 4.0 MB`) | `4.00 MB` | `1.668` / `1.687` | `1.165 + 0.502` | `28.42%` / `29.11%` | **`9.74`** / `24.20 µs/tok` |
| **`v19` (`<= 4.0 MB` int8, `18.6%` MH+Split)** | **`4.00 MB`** | **`1.646`** (`1.646`) | **`1.154 + 0.492`** | `28.85%` / **`42.37%`** | `18.72 µs/tok` (`53.4k/s`) |
| `v15` (`<= 8.0 MB` int8) / `v16` (`<= 8.0 MB`) | `8.00 MB` | `1.623` / `1.628` | `1.135 + 0.488` | `29.47%` / `30.38%` | `11.70` / `26.74 µs/tok` |
| **`v19` (`<= 8.0 MB` int8, `18.6%` MH+Split)** | **`8.00 MB`** | **`1.601`** (`1.605`) | **`1.129 + 0.472`** | `29.67%` / `43.68%` | `22.92 µs/tok` (`43.6k/s`) |
| `v15` (`<= 16.0 MB` int8) / `v16` (`<= 16.0 MB`) | `16.00 MB` | `1.600` / `1.604` | `1.118 + 0.483` | `29.99%` / `30.75%` | `14.07` / `28.55 µs/tok` |
| **`v19` (`<= 16.0 MB` int8, `18.8%` MH+Split)** | **`16.00 MB`** | **`1.581`** (`1.591`) | **`1.118 + 0.463`** | `29.78%` / `43.98%` | `29.34 µs/tok` (`34.1k/s`) |
| `v15` Full `int8` / `v16` Full `int8` | `105.23 MB` / `108.43 MB` | `1.579` / `1.587` | `1.102 + 0.477` | `30.20%` / **`31.24%`** | `11.35` / `24.89 µs/tok` |
| **`v19` Pass-1 Full `int8` (Multi-Hot only)** | `121.24 MB` | **`1.574`** (`1.589`) | `1.115 + 0.459` | `29.97%` / `43.79%` | `17.12 µs/tok` (`58.4k/s`) |
| **`v19` Pass-1+2 Full `int8` (+ Error Splits)** | `161.71 MB` | **`1.555`** (`1.571`) | **`1.099 + 0.456`** | `30.76%` / `44.93%` | `21.37 µs/tok` (`46.8k/s`) |

- **Pareto Shift Without Clause Explosion**: `v19` broke past `v15`'s `1.579` ceiling on 50 MB WT103 down to **`1.555` BPB** (`-0.024` vs `v15`, `-0.032` vs `v16`), delivering **`~2×` memory compression at constant BPB** across strict byte caps (`8 MB` `v19 = 1.601` matches `16 MB` `v15 = 1.600`; `16 MB` `v19 = 1.581` virtually ties `105 MB` Full `v15 = 1.579`; `4 MB` `v19 = 1.646` beats `3.88 MB` FP32 `CleanGPT = 1.820` by `-0.174` BPB at `285×` faster per token) while stabilizing cleanly at `18.6%–18.8%` MH+Split weight share.

### Track 2 — Same-Latch Winograd Coreference (`logs/v19_winograd_coref.log`, `128 B` Multi-Hot CAM)

Two same-gender entities share the exact same coarse latch (`L_fem` or `L_mal`) in a transfer sentence, followed by intervening cross-gender distractors and causal-cue pronoun follow-ups (`Agent` vs. `Recipient`, balanced 50/50) across 100% unseen OOD names, items, doors, places, and times:

| Probe / Model (`logs/v19_winograd_coref.log`) | Val-Seen (`200`) | **Val-OOD (`200`)** | **Val-OOD-Long (`200`)** | Footprint / Latency |
| :--- | :---: | :---: | :---: | :---: |
| **Probe A (1-Hop Winograd)** — `v17` (no coref) | `6.5%` | `0.0%` | `0.0%` | — |
| **Probe A** — `v18 / v19-Pass1` (1-slot coarse latch) | `25.5%` | `26.5%` (`Ag 0%, Rc 53%`) | `29.0%` | — |
| **Probe A** — `FP32 CleanGPT` (`281k`, `450` st) | `0.0%` | `0.0%` | `0.0%` | — |
| **Probe A — `v19` Pass-2 Multi-Hot + Error-Split CAM** | **`100.0%`** | **`96.0%`** (`Ag 96%, Rc 96%`) | **`95.0%`** (`Ag 91%, Rc 99%`) | `732 µs/tok` |
| **Probe B (2-Hop `'it'` + Winograd + `<thought>`)** — `v17` | `9.0%` | `1.5%` | `4.0%` | — |
| **Probe B** — `v18 / v19-Pass1` (`H1 = 100%` on all 3) | `38.0%` | `23.0%` | `47.5%` | — |
| **Probe B** — `FP32 CleanGPT` (`281k`, `450` st, `<thgt>`) | `5.5%` | `0.0%` | `0.0%` | — |
| **Probe B — `v19` Pass-2 Multi-Hot + Error-Split + `<thgt>`** | **`100.0%`** *(H1 `100%`)* | **`100.0%`** *(H1 `100%`, `0` loops)* | **`100.0%`** *(H1 `100%`, `0` loops)* | **`138.3 KB`** (`128 B` CAM) / `1,099 µs/tok` |

```text
Auto-Recruited Error-Driven Role Splits from Frozen Pass-1 Boltzmann Surprise (Probe B, Zero Word Lists):
  split_latches=[0, 1] (L_fem & L_mal split; L_it left untouched — 0 collisions!)
    ERROR_SPLIT[ROLE_0 (Agent)]     triggers=['weary', 'proud', 'generous', 'had', 'apologized', 'exhausted', 'quickly', 'departed']
    ERROR_SPLIT[ROLE_1 (Recipient)] triggers=['relieved', 'loudly', 'cheered', 'delighted', 'thrilled', 'grateful']

Sample Autonomous v19 Extreme Extrapolation Winograd Trace (Val-OOD-Long, 100% Unseen Entities):
  ... syla , the lady from the western cliff after crossing the frozen pier since spring , gave the sage flask to nyra , the woman near the broken arch at daybreak , . the ruby mask , an ancient talisman ... , was forged by twilight . keln , the knight ... , arrived by twilight . she ... carries the opal flute and looked relieved . she ... holds the ruby mask and had apologized . the glass door ... needs it . ... which person unseals the glass door ?
    -> <thought> ruby mask -> syla </thought> syla   [True: ruby mask -> syla]
```

## v20 Unified Multi-Hot + Error-Split + 4-Head `POPCNT` Attention Engine (`tsetlin_v20_unified_kernel.c`, `tsetlin_lm_v20_unified.py`)

Fuses `v19`'s Multi-Hot Distributed Bit-Codes (`K = 8/256`) + Frozen Pass-1 Error-Driven Splits with `v16`'s 4-Head 128-bit hardware-`POPCNT` sparse attention (`H0` Exact Induction, `H1` Fuzzy Semantic Induction, `H2` `Q_next × Q_doc`, `H3` Rare-Entity Salience) + Attended-Concept table (`W_acls`) in one **zero-float, zero-backprop, zero-word-list pure-C99 engine** (`0` floating-point instructions verified by `objdump -d`):

- **Pass-3 Zero-Interference Residual Attention Fusion**: Trains `(w_attn, W_gate, W_acls, w_echo, bias)` strictly on top of frozen `v19` Pass-1+2 `int8` logits while preserving 5-channel exact echo alongside `H0–H3` attention, paired with unbiased pure-integer stochastic rounding (`stoch_scale_div256`) — flipping `v16`'s joint-training BPB penalty into a uniform **`-0.033` to `-0.038` BPB** + **`+1.53%` to `+1.96%` Top-1** win across every budget.
- **Strict Byte Accounting & Hardware `POPCNT`**: Inline `__builtin_popcountll` eliminates `v16`'s `24 KB` popcount lookup tables (`0 B`) and `int8` gates halve gate RAM (`2.0 KB`), billing all `599.5 KB` of static overhead (`213.5 KB` `v19` + `386.0 KB` `POPCNT`) strictly inside every `4 / 8 / 16 MB` budget, with all 4 attention heads executed live inside `CLOCK_MONOTONIC`.

### 1. WikiText-2 (`10.9 MB`, `2.70M` BPE-8192 toks → Exact `Val-100KB` = `100,000` Raw Bytes)

| Model (`logs/v20_wt2_8k.log`) | Exact Footprint | **Val-100KB BPB** (`nat96`) | `Cls + Wrd` | **Causal `V=8K` T1 / T3** | Live Bare-CPU Decode |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `v15` / `v16` / `v19` (`<= 4.0 MB`) | `4.00 MB` | `1.784` / `1.785` / `1.766` | `1.243 + 0.523` *(v19)* | `26.01%` / `27.51%` / `25.90%` T1 | `10.3–24.2 µs/tok` |
| **`v20` Unified (`<= 4.0 MB`)** | **`4.00 MB`** | **`1.729`** (`1.732`) | **`1.217 + 0.512`** | **`27.61%` / `40.62%`** | `35.71 µs/tok` (`28.0k/s`) |
| Unpruned `MKN-4` | `42.02 MB` | `1.772` | — | `25.3%` / `38.1%` | `868.4 µs/tok` |
| `v15` / `v16` / `v19` (`<= 8.0 MB`) | `8.00 MB` | `1.770` / `1.765` / `1.751` | — | `25.96%` / `27.54%` / `25.61%` T1 | `12.5–26.1 µs/tok` |
| **`v20` Unified (`<= 8.0 MB`)** | **`8.00 MB`** | **`1.708`** (`1.714`) | **`1.208 + 0.499`** | **`27.89%` / `41.11%`** | `41.96 µs/tok` (`23.8k/s`) |
| `v15` / `v16` / `v19` Full `int8` | `40.8 / 44.8 / 66.6 MB` | `1.761` / `1.752` / `1.725` | `1.223 + 0.503` *(v19)* | `26.22%` / `27.98%` / `26.28%` T1 | `10.0–22.8 µs/tok` |
| **`v20` Unified Full `int8`** | `67.03 MB` | **`1.688`** (`1.697`) | **`1.199 + 0.489`** | **`28.23%` / `41.10%`** | `39.82 µs/tok` (`25.1k/s`) |

### 2. WikiText-103 (`50.0 MB`, `12.62M` BPE-8192 toks → Exact `Val-100KB` = `100,000` Raw Bytes)

| Model (`logs/v20_wt103_50m_*.log`) | Exact Footprint | **Val-100KB BPB** (`nat96`) | `Cls + Wrd` | **Causal `V=8K` T1 / T3** | Live Bare-CPU Decode |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `CleanGPT` (`1.02M` params, `7.2k` st) | `3.88 MB` FP32 | `1.820` | — | `30.6%` / `46.1%` *(1K)* | `5,328.2 µs/tok` (`188/s`) |
| `v15` / `v16` / `v19` (`<= 4.0 MB`) | `4.00 MB` | `1.668` / `1.687` / `1.646` | `1.154 + 0.492` *(v19)* | `28.42%` / `29.11%` / `28.85%` T1 | `9.7–24.2 µs/tok` |
| **`v20` Unified (`<= 4.0 MB`)** | **`4.00 MB`** | **`1.612`** (`1.614`) | **`1.132 + 0.480`** | **`30.54%` / `43.96%`** | `50.65 µs/tok` (`19.7k/s`) |
| `v15` / `v16` / `v19` (`<= 8.0 MB`) | `8.00 MB` | `1.623` / `1.628` / `1.601` | `1.129 + 0.472` *(v19)* | `29.47%` / `30.38%` / `29.67%` T1 | `11.7–26.7 µs/tok` |
| **`v20` Unified (`<= 8.0 MB`, `20.2%` ext)** | **`8.00 MB`** | **`1.568`** (`1.576`) | **`1.108 + 0.460`** | **`31.10%` / `45.17%`** | `39.34 µs/tok` (`25.4k/s`) |
| `v15` / `v16` / `v19` (`<= 16.0 MB`) | `16.00 MB` | `1.600` / `1.604` / `1.581` | `1.118 + 0.463` *(v19)* | `29.99%` / `30.75%` / `29.78%` T1 | `14.1–29.3 µs/tok` |
| **`v20` Unified (`<= 16.0 MB`, `19.4%` ext)** | **`16.00 MB`** | **`1.547`** (`1.558`) | **`1.097 + 0.450`** | **`31.55%` / `45.64%`** | `53.34 µs/tok` (`18.7k/s`) |
| `v15` / `v16` / `v19` Full `int8` | `105 / 108 / 162 MB` | `1.579` / `1.587` / `1.555` | `1.099 + 0.456` *(v19)* | `30.20%` / `31.24%` / `30.76%` T1 | `11.4–24.9 µs/tok` |
| **`v20` Unified Full `int8`** | `162.20 MB` | **`1.522`** (`1.540`) | **`1.079 + 0.443`** | **`32.29%` / `46.14%`** | `43.81 µs/tok` (`22.8k/s`) |

- **10×–13× Pareto Compression & Semantic Attention Dominance**: `4.00 MB` `v20` (`1.612`, `30.54%` T1) beats `8 MB` `v15/v16`, beats `3.88 MB` FP32 `CleanGPT` (`1.820`) by **`-0.208` BPB** at **`105×` faster per token (`~157×` per byte)**, and beats `105 MB` Full `v15` (`30.20%`) on Top-1; `8.00 MB` `v20` (`1.568`) beats Full `v15` (`1.579`) and Full `v16` (`1.587`) at `13×` smaller size; `16.00 MB` `v20` (`1.547`, `31.55%` T1) beats **`161.71 MB` Full `v19`** (`1.555`, `30.76%` T1) at `10.1×` smaller size. On 50 MB WT103, **Head-1 Fuzzy Semantic Induction** (`w_attn_wrd = 327`) surpassed verbatim `H0` (`293`), pushing Zero-Exact-Match Recall@8 to **`36.3%`** (`35.5%` WT2) and cutting probe entropy `-0.120 bits/tok` (`-0.192` WT2) over identical frozen `v19` weights.
- **Guardrail-2 + 3-Gram No-Repeat Prose (`logs/v20_wt103_50m_gen.log`)**: Generation-only 3-gram suppression + Guardrail-2 recency penalty achieves **0 / 3 loops** in `INT-K4` continuations (`"...As the storm moved north , the wave was upgraded to a hurricane warning from the storm . The winds up the coast near the northwestern Caribbean Sea on the storm in the eastern Pacific Ocean ."`), while highlighting the next architectural frontier: grounded multi-turn Q&A and factual working-memory control (`v21`).

## v21 Grounded Real-Wikipedia Fact-Card Q&A & Multi-Turn Chat on Frozen `v20` Backbone (`tsetlin_v21_qa_kernel.c`, `tsetlin_lm_v21_grounded_qa.py`)

Attaches a **`631.1 KB` bit-exact `int8` modular Pass-4A/4B/4C overlay** directly onto the **100% read-only Frozen 50 MB WT103 `v20` Backbone** (`0` floating-point instructions in both `libtsetlin_v20.so` & `libtsetlin_v21.so` verified via `objdump -d`, zero backpropagation, zero hardcoded English word/stop-word/question/negation lists), benchmarked on **100% real human-written SQuAD v1.1** (`250–850 B` fact cards, `0` article overlap) and **5-domain multi-turn CoQA** (`wikipedia`, `cnn`, `race`, `gutenberg`, `mctest`, 100% causal predicted history; verbatim logs in [`logs/v21_*.log`](logs/)):

- **Modular Zero-Forgetting Post-Training (`5.1s` on 1 CPU core across `37,618` real turns)**: Multi-Turn Focus-CAM + 4-signal hardware-`POPCNT` retriever (`<thought>`), Pass-4A Boltzmann Multi-Hot Role-CAM (`433.2 KB`, fusing learned Frozen-`v20` surprise transitions `W_q0_v20`), Pass-4B frozen-Pass-4A `LOG2_Q16_LUT` error-driven conjunction splits (`72.0 KB`), Pass-4C Top-24 Joint Span Boltzmann Reranker (`36.0 KB`), and a decoupled polarity head (`17.2 KB`, auto-discovering `'no' (+327)`, `'not' (+206)`, `'never' (+163)`, `'yet' (+142)` purely from data).

### 1. Zero-Forgetting Proof & Matched FP32 `CleanGPT` Control (`logs/v21_eval.log`, `logs/v21_neural_ctrl.log`)

| Model (`BPE-8192`) | SFT Paradigm / Time | Pre-SFT WT103 `Val-100KB` | Post-SFT WT103 `Val-100KB` | **WT103 Forgetting** | Unseen SQuAD EM / F1 | **Grounded Answer BPB** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `CleanGPT` (`1.73M`, `6.59 MB` FP32) | AdamW Backprop (`160` st, `44.9s`) | `2.334` (`10.64%` T1) | `2.641` (`5.68%` T1) | **`+0.307` BPB** *(T1 −47%)* | `0.00%` / `0.23%` *(250)* | `2.964` *(vs `3.101` 0-shot)* |
| **`v21` Unified (`Frozen v20 + 631 KB P4`)** | **Zero-Float Boltzmann (`5.1s`, 1 core)** | **`1.522`** (`32.29%` T1) | **`1.522`** (`32.29%` T1) | **`+0.000` BPB** *(`0 / 25,443` diffs)* | **`31.64%` / `41.48%`** *(1,441)* | **`1.106`** *(500 cards)* |

### 2. Track A (Real SQuAD v1.1, `1,441` Unseen Cards) & Track B (Real 5-Domain CoQA, `200` Dialogs / `3,108` Turns, 100% Causal)

| Benchmark / Ablation | Metric Breakdown | Bare-CPU Latency |
| :--- | :--- | :---: |
| **SQuAD** Unsupervised IDF+Shape Heuristic (`0` train) | `EM = 3.75%` \| `F1 = 7.74%` *(Sent Retrieval `R@1 = 77.72%`, **`R@2 = 88.06%`**)* | — |
| **SQuAD** `v21` Pass-4A → `+4B Splits` → `+4C Rerank` | `EM: 30.19% → 30.88% → 31.23%` \| `F1: 39.04% → 40.37% → 41.53%` | `13.2–28.0 µs/turn` |
| **SQuAD `v21` UNIFIED (`Frozen v20 + 4A+4B+4C`)** | **`EM = 31.64%` (`1-ref 26.79%`)** \| **`F1 = 41.48%` (`1-ref 37.84%`)** | **`26.0 µs/turn` (`38.5k/s`)** |
| **SQuAD Grounded Answer BPB (`500` cards, `V=8K`)** | `Frozen v20 Alone = 1.849` \| `Pass-4 Alone = 1.923` → **`v21 Fused = 1.106`** (**`-0.744` / `-0.817` BPB**) | — |
| **CoQA** `v21` Ablation (NO Multi-Turn Focus-CAM) | `Overall F1 = 27.46%` (`EM 21.78%`) \| `T1 = 37.92%`, `T2+ = 26.74%` \| `Sent R@1/R@2 = 40.8%/51.2%` | `24.6 µs/turn` |
| **CoQA `v21` UNIFIED (WITH Focus-CAM, Causal)** | **`Overall F1 = 27.87%` (`EM 21.98%`)** \| `T1 = 38.98%`, `T2+ = 27.10%` \| `Polar Det = 94.8%` (`Y/N 52.2%`) \| **`Sent R@2 = 56.4%`** (`+5.2%`) | **`27.6 µs/turn` (`36.2k/s`)** |

- **Per-Domain CoQA F1 (5 Real Domains)**: `mctest = 33.3%` | `wikipedia = 31.9%` | `cnn = 25.8%` | `race = 25.5%` | `gutenberg = 23.4%`.
- **Honest Limits Exposed**: Unsupervised decimal splitting (`£1.3bn` split on `'.'`), open-domain paraphrase retrieval (`"vanish" ↔ "wiped off the page of time"`), and polar entailment/contradiction (`52.2%` Yes/No despite `94.8%` polar detection) define the next semantic NLI & coreference frontier (`v22`).

## v22 Wall-1 Proof: Pass-4D Semantic Entailment & Contradiction Overlay (`tsetlin_v22_nli_kernel.c`, `tsetlin_lm_v22_entailment.py`)

Breaks past `v21`'s `52.15%` Yes/No polarity ceiling and clears the `75%–80%+` held-out binary entailment/contradiction bar on top of the **100% read-only Frozen 50 MB WT103 `v20` Backbone** (`0` floating-point instructions via `objdump -d` across `libtsetlin_v20.so`, `libtsetlin_v21.so`, and `libtsetlin_v22.so`; zero backpropagation; zero hardcoded English word/negation/antonym lists; verbatim logs in [`logs/v22_*.log`](logs/)):

- **Unsupervised WT103 Skip-2 Contrast Graph (`25.6 KB`, `5,236` pairs)**: OR-pooled lowercase 128-bit `POPCNT` Dice (`>= 0.52`) + bidirectional skip-2 symmetry cleanly separates mutually exclusive antonyms/co-hyponyms (**`17/17`** test antonyms flagged: `north↔south`, `east↔west`, `male↔female`, `black↔white`, `inside↔outside`, `two↔three`, `more↔less`) from asymmetric collocations (**`0/6`**: `hall↔fame`, `mexico↔gulf`, `year↔old`) and distributional synonyms (**`0/10`**: `large↔big`, `begin↔start`, `film↔movie`).
- **Two-Stage Zero-Interference Pass-4D Overlay (`1,107.7 KB` bit-exact `int8`)**:
  1. **Pass-4D-1 Pure NLI Core (`1,041.8 KB` `int8`)**: Boolean XOR tokens (`H\P`, `P\H`, `H∩P`), signed Count-Sketch bigram/trigram XOR, subset monotonicity (`unaligned_h` vs. `unaligned_p`), frozen-`v20` `POPCNT` min/mean support, pure-integer numeric comparison, 5-tier aligned substitutions, and `32,768` non-linear `Pass-4D-1B` error-driven conjunction splits — trained across **100% official MNLI (`392,702`) + `300,000` SNLI (`692,702` pairs)** in **`11.4s`** on 2 CPU cores (`1.58 µs/pair` = `633k pairs/s`).
  2. **Pass-4D-2 Modular QA-Polarity Adapter (`65.9 KB` sparse `int8`)**: Trained strictly atop frozen 3-way Pass-4D-1 integer logits `(sc_E, sc_N, sc_C)` in `0.06s`, unlocking both Contradiction (`E−C`) and Unsupported/Neutral (`E−N`) signals for BoolQ & CoQA Yes/No with zero drift on NLI or WT103.

### 1. Strict Ablation Ladder & Matched FP32 `CleanGPT-NLI` Control (Official Real Validation Splits)

| Model / Ablation (`logs/v22_train.log`, `logs/v22_neural_ctrl.log`) | Overlay `int8` | Latency | **MNLI-M** (`9,815`) Bin / 3-Way | **MNLI-MM OOD** (`9,832`) Bin / 3-Way | **SNLI** (`9,842`) Bin / 3-Way | **BoolQ** (`3,270`) Raw / Bal | **CoQA-YN** (`650`) Raw / Bal | WT103 Drift |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Majority Class Baseline | — | — | `50.0%` / `35.4%` | `50.0%` / `35.2%` | `50.0%` / `33.8%` | `62.2%` / `50.0%` | `52.9%` / `50.0%` | — |
| `CleanGPT-NLI` (`1.72M` FP32, `90.1s` FT) | `6.57 MB` FP32 | `2,708 µs` | `50.07%` / `34.10%` | `50.70%` / `36.10%` | `49.63%` / `33.10%` | `62.50%` / `50.00%` | `52.92%` / `50.00%` | **`+0.383` BPB** |
| `Abl 0`: XOR Unigrams Only | `64.1 KB` | `0.29 µs` | `75.48%` / `60.90%` | `76.01%` / `61.68%` | `87.23%` / `72.45%` | `45.90%` / `54.15%` *(0-shot)* | `56.00%` / `57.53%` *(0-shot)* | `+0.000` BPB |
| `Abl 1`: Pass-4D-1A (NO WT103 CG) | `664.3 KB` | `0.83 µs` | `77.20%` / `62.82%` | `77.97%` / `62.81%` | `89.00%` / `75.36%` | `51.10%` / `55.47%` *(0-shot)* | `58.00%` / `57.50%` *(0-shot)* | `+0.000` BPB |
| `Abl 2`: Pass-4D-1A (+WT103 CG) | `689.8 KB` | `0.78 µs` | `77.35%` / `62.67%` | `78.25%` / `63.49%` | `89.33%` / `75.75%` | `54.37%` / `56.41%` *(0-shot)* | `58.62%` / `57.83%` *(0-shot)* | `+0.000` BPB |
| **`v22` Pass-4D-1 (+32k 4D-1B Splits)** | **`1,041.8 KB`** | **`1.58 µs`** | **`77.72%` / `63.49%`** | **`78.89%` / `64.11%`** | **`89.90%` / `76.18%`** | `54.68%` / `56.81%` *(0-shot)* | **`60.00%` / `59.32%`** *(0-shot)* | **`+0.000` BPB** |
| **`v22` UNIFIED (+Pass-4D-2 QA Adapter)** | **`1,107.7 KB`** | **`1.94 µs`** | **`77.72%` / `63.49%`** | **`78.89%` / `64.11%`** | **`89.90%` / `76.18%`** | **`65.93%` / `62.85%`**\* | **`62.15%` / `61.39%`**\* | **`+0.000` BPB** |

*\*Train-only pure-integer balanced margin calibration (`BoolQ`: uncalibrated `65.93% / 60.18% Bal`, calibrated `62.85% Bal [T=65.7%, F=60.0%]`; `CoQA-YN`: uncalibrated `61.69% / 60.74% Bal`, vs. `59.85% / 58.80%` QA-only without frozen Pass-4D-1). Neural control note: under matched CPU fine-tuning (`90.1s` / `5,760` pairs, `1,714×` slower decode), `CleanGPT-NLI` stalls on the majority saddle while forgetting `+0.383` BPB (`T1: 11.74% → 3.93%`); GPU-scale pretrained `BERT/RoBERTa-base` (~440 MB FP32) remains stronger (~84–88% 3-way MNLI).*

### 2. Zero-Word-List Negation, SQuAD Decimal Fix & Full Causal CoQA Integration (`logs/v22_eval.log`)
- **Auto-Discovered Negation & Double-Negation Cancellation**: Boolean XOR cleanly learned contradiction weights on unmatched negation (`H\P`, `P\H`) and entailment weights on matched double-negation (`H∩P`) with zero word lists — `'not'[H\P=+82, P\H=+42, H∩P=-38]`, `'never'[+217, +6, -30]`, `'only'[+117, +27, -36]`, `'without'[+65, -3, -31]`; learned `W_stier` (`C−E`): **`T1:WT103-ContrastGraph = +24.0`** > `T2:NumericClash = +23.0` > `T3:ProperNounClash = +21.5` >> `T4:v20-POPCNT-Synonym = +5.5` > `T5:SameSlot = -8.0`.
- **Full `3,108`-Turn 100%-Causal CoQA Integration (`v21` → `v21 + v22 Pass-4D`)**: Overall F1 **`27.87% → 29.11%` (`+1.25%`)**, Overall EM **`21.98% → 23.17%` (`+1.19%`)**, Causal Polar Yes/No **`52.15% → 58.00%` (`+5.85%`, Balanced `50.21% → 57.43%`, No-Recall `17.0% → 47.7%`)** at `34.3 µs/turn`.
- **SQuAD v1.1 Decimal `.` Fix**: Pure `char_shape` digit-attachment guard (`split_sentences_v22`) repaired `98` broken decimal splits across `1,441` unseen cards with zero retraining, lifting **EM `31.64% → 32.13%` (`+0.49%`)** and **F1 `41.48% → 41.89%` (`+0.41%`)**.
- **Bit-Exact Zero-Forgetting**: Frozen `v20` + Pass-4D attached retains exact **`1.522` BPB / `32.29%` T1 (`0 / 25,443` logit diffs)** on 50 MB WT103 `Val-100KB`.

## v23 Wall-2 Benchmark: Pass-4E Generative SFT & Instruction Following on Frozen `v20` (`tsetlin_v23_gen_kernel.c`, `tsetlin_lm_v23_generative_sft.py`)

Tests **Wall #2 (Coherent Generative Synthesis & Instruction Following)** by freezing the 50 MB WT103 `v20` backbone (`write=False`, bit-exact `max_abs_diff = (0, 0)` vs. `libtsetlin_v20.so`) and training a modular zero-float, zero-backprop **Pass-4E Generative SFT Overlay** in pure C99 (`0` floating-point instructions verified via `objdump -d` on both `libtsetlin_v20.so` and `libtsetlin_v23.so`; zero hardcoded English constraint/stop word lists; verbatim logs in [`logs/v23_*.log`](logs/)). Trained on **`14,892`** strictly disjoint real instruction pairs (`1,420,380` response tokens: `6,500` Dolly-15k + `5,500` Alpaca-cleaned + `2,892` Tulu-3-IF) and evaluated on held-out **`Val-BPB`** (`800` pairs / `80,263` toks / `278,378 B`), **`Val-Synth`** (`200` real prompts across 4 categories), and strict zero-shot official **`Google IFEval`** (`208` prompts / `236` constraints).

- **Architecture (`Pass-4E` Residual Additive Overlay)**:
  - **Pass-4E-A (`38,000` S1 + `48,000` S2 clauses)**: Pure-integer Q16 `EXP_LUT` Boltzmann residual clauses over local response transitions + causal structural registers (list item counter, sentence counter, response length bucket, predicted mode) + 4-head prompt cross-attention (`inst` / `ctx` lexical + `POPCNT` semantic paraphrase salience, learned `w_xwrd = [190, 322, 83, 51]`).
  - **Pass-4E-B Error-Driven Surprise Splits**: Recruits dedicated non-linear conjunction splits on high-surprise SFT contexts, plus pure-integer CSR pruning & 1-epoch masked `int8` recalibration to `4.00 MB` (`3.64 MB` actual) and `8.00 MB` (`7.63 MB` actual).
  - **Data-Discovered `Pass-4E-Scope/Ban/Mode` (Zero Hardcoded Word Lists)**: Trained from corpus co-occurrence alone (`Mode Acc = 87.4%`, `Target-Items Acc = 87.0%`, `Target-Sents Acc = 58.1%`; unsupervised sentence terminators `'\n'`, `'.'`; auto-discovered negative scope / `no_comma` / `english_lowercase` triggers).

### 1. Strictly Monotonic `Val-BPB` Ablation Ladder (`800` Held-Out Pairs / `278.4 KB`, `logs/v23_train.log`)

| Model / Ablation | Overlay `int8` | `BPB@96` | **Calibrated BPB** | **Causal Top-1** | **Causal Top-3** | Latency | WT103 Drift |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `CleanGPT-SFT` (`1.73M` FP32, `360+360` steps) | `6.62 MB` FP32 | — | `2.454` | `11.59%` | `20.20%` | `4,455.7 µs/tok` | **`+0.181` BPB** |
| `0. Frozen v20 Alone` (0-Shot, NO Pass-4E) | `0 B` | `2.956` | `2.617` (`192/160`) | `18.63%` | `28.87%` | `30.4 µs/tok` | `+0.000` BPB |
| `1. Pass-4E-A Alone` (NO Frozen `v20`) | — | `1.947` | `1.926` (`112/96`) | `25.69%` | `39.37%` | `14.8 µs/tok` | — |
| `2. v23 Pass-4E-A Local` (NO Struct / XAttn) | — | `1.806` | `1.765` (`128/112`) | `29.81%` | `43.44%` | `37.9 µs/tok` | `+0.000` BPB |
| `3. v23 Pass-4E-A Full` (+Struct +XAttn +POP) | — | `1.837` | `1.760` (`144/112`) | `30.90%` | `44.75%` | `48.6 µs/tok` | `+0.000` BPB |
| **`4. v23 UNIFIED Full int8` (+Pass-4E-B Splits)** | **`21.75 MB`** | `1.817` | **`1.748`** (`128/112`) | **`31.33%`** | **`45.25%`** | **`52.0 µs/tok`** | **`+0.000` BPB** |
| `5. v23 UNIFIED 4.00 MB CSR + Recalib` | `3.64 MB` (`thr=113`) | `1.836` | `1.770` (`128/112`) | `31.00%` | `44.63%` | `48.2 µs/tok` | `+0.000` BPB |
| `6. v23 UNIFIED 8.00 MB CSR + Recalib` | `7.63 MB` (`thr=37`) | `1.829` | `1.756` (`128/112`) | `31.20%` | `44.98%` | `59.3 µs/tok` | `+0.000` BPB |

### 2. Generative Synthesis (`Val-Synth`, `200` Prompts) & Zero-Shot Official `Google IFEval` (`236` Constraints, `logs/v23_eval.log`)

| Model | Avg Toks | `4g-Loop` | `Dist-2 / Dist-3` | Closure | `POP-Rel` | `Orig-3` | `ListEx` | `1-Sent` | **Zero-Shot `IFEval`** (`236`) | Gen Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `CleanGPT-SFT` (`1.73M` FP32) | `14.9` | `19.5%` | `48.0 / 49.6%` | `48.5%` | `10.1%` | `0.0%` | `0.0%` | `76.0%`\* | `5.1%` (`12/236`) | `4,455.7 µs/tok` |
| Frozen `v20` Alone (`K=1`) | `91.5` | `6.0%` | `87.4 / 98.9%` | `4.0%` | `50.1%` | `97.6%` | `0.0%` | `0.0%` | `29.7%` (`70/236`) | `136.6 µs/tok` |
| `Pass-4E-A` Alone (NO `v20`, `K=1`) | `36.6` | `0.0%` | `98.7 / 100.0%` | `94.0%` | `41.5%` | `99.6%` | `56.0%` | `78.0%` | — | `91.2 µs/tok` |
| `v23 4.00 MB CSR` (`K=1`) | `54.9` | `0.0%` | `95.3 / 99.8%` | `75.5%` | `46.3%` | `95.7%` | `44.0%` | `62.0%` | — | `176.2 µs/tok` |
| `v23 8.00 MB CSR` (`K=1`) | `55.3` | `2.0%` | `94.7 / 99.1%` | `78.5%` | `46.8%` | `95.2%` | `36.0%` | `62.0%` | `41.9%` (`99/236`) | `202.3 µs/tok` |
| **`v23 Full int8` (`K=1` Greedy)** | `52.7` | `1.0%` | `95.7 / 99.7%` | **`80.5%`** | `45.8%` | `94.9%` | **`50.0%`** | **`66.0%`** | **`48.3%` (`114/236`)** | `189.2 µs/tok` |
| **`v23 Full int8` (`K=4` Int-Sharp)** | `52.9` | **`0.0%`** | **`96.7 / 98.8%`** | `76.0%` | `46.5%` | `95.3%` | `48.0%` | `62.0%` | — | `178.9 µs/tok` |

*\*`CleanGPT-SFT` scores `76.0%` on `1-Sent` only because it collapses to short generic loops (`AvgTok = 14.9`, `"The is a other of the world."`, `Orig-3 = 0.0%`). On zero-shot `Google IFEval`, `v23 Full int8` lifts `no_comma` `0.0% → 51.5%`, `number_bullet_lists` `0.0% → 22.6%`, `english_lowercase` `2.6% → 12.8%`, `number_sentences` `49.0% → 54.9%`, with `forbidden_words = 81.6%` (auto-trigger recall with zero word lists: `FW = 19.7%`, `NoComma = 30.3%`, `Lowercase = 12.8%`). On `12` clean unseen OOD probes, `v23` lifts structural adherence `0/7 → 5/7` and negative compliance `11/12 (91.7%) → 12/12 (100.0%)`.*

### 3. Unfiltered Verbatim Samples — Structural Wins & Honest Semantic Failures (`logs/v23_eval.log`)

```text
--- Structural & Negative-Constraint Wins (Unfiltered Fixed Indices) ---
  [Prompt #101] Generate two marketing taglines for a health-focused tech product.
    v23 (K=1)  : 1. "The healthy, mask - 'G Impact of the marketing, and what is now.
                 2. "According to the market-focused, and it is one of the most important.
  [OOD #2] Explain how rain forms in one sentence without using the word 'cloud'.
           (Auto-Detected Forbidden-CAM=['word', 'cloud'] | Mode=0 Items=0 Sents=1)
    v23 (K=1)  : The rainy, I can't wait for a smooth and efficiently.

--- Honest Semantic & Factual Failures (Unfiltered Fixed Indices) ---
  [Prompt #1] What is the difference between a road bike and a mountain bike?
    v23 (K=1)  : Requo is a type of biodiversity and the difference between the two is the differion has been a significant amount of money and a large number of people around the world. The mountain is a large venue, the country has been in the past year-flowers.
  [Prompt #50] Which companies have the Paypal Mafia founded?  (Ctx: PayPal Mafia passage...)
    v23 (K=1)  : The Mafia, Yammer. It was founded in 1882 - This is a great way to be a Space, I have the Payton.
  [Prompt #150] Rewrite the sentence into more descriptive form: The food was delicious.
    v23 (K=1)  : The food was delicious.
  [OOD #5] List 4 ways to save water at home without using the word 'shower'.
    v23 (K=1)  : As an AI, I don't have the ability to save money.
```

- **Honest Wall #2 Verdict — PARTIAL PASS**:
  - **What Passed**: Modular zero-forgetting generative SFT works cleanly (`-0.869` CalBPB & `+12.70%` Top-1 over frozen `v20` while keeping exact **`1.522` BPB / `+0.000` drift** on WT103 `Val-100KB`, vs. `CleanGPT-SFT`'s `+0.181` BPB forgetting); `4g-Loop` drops `6.0% → 0.0%–1.0%`; sentence closure jumps `4.0% → 80.5%`; zero-word-list `Google IFEval` lifts `29.7% → 48.3%`; and OOD structural/negative control hits `5/7` / `12/12` (`100%`) at `~189 µs/tok` with `0` FP instructions.
  - **What Did NOT Pass Yet**: Free-form 50–100 token answers still drift syntactically and hallucinate facts (`"founded in 1882"`, `"Requo is a type of biodiversity"`, `"save water" → "save money"`). Additive shallow clause voting (`Pass-4E` over local `n`-grams + bag-of-prompt salience) can control *format*, *closure*, and *bans*, and steer *topic keywords*, but cannot yet maintain multi-clause compositional propositions or grounded paraphrase synthesis without deeper hierarchical representations (**Wall #4: Stacked Boolean Depth**) and iterative planning (**Wall #5: Variable-Length `<thought>` Verifier RL**).

## v24 Wall-4 Falsification Test: Stacked Boolean Depth (`L1 → L2`) vs. Equal-Byte Flat L1 (`tsetlin_v24_depth_kernel.c`, `tsetlin_lm_v24_stacked_depth.py`)

Strict equal-byte (`<= 8.00 MB` exact, all overhead billed), equal-data (`WikiText-2` `BPE-8192`, `2,698,410` train toks, `Val-100KB` = `25,443` toks / `100,000 B`) head-to-head falsification test of **true vertical boolean depth** — where Layer 2 strictly reads Layer 1's emitted `128`-bit `K`-hot latent codes (`2.75 KB` unsupervised Popcount codebooks), discrete L1 winners (`p1/p2/q1/w1/w2`), local-vs-contextual conflict dynamics, and 48-step rolling latent state `Z_roll` with **zero raw surface tokens**, **zero floats at inference (`0` FP instructions on both `libtsetlin_v19.so` and `libtsetlin_v24.so` via `objdump -d`)**, **zero backpropagation**, and **zero hardcoded word lists** (verbatim logs in [`logs/v24_*.log`](logs/)).

### 1. Strict Equal-Byte (`<= 8.00 MB`) & Asymptotic Ceiling Comparison (`Val-100KB`, `logs/v24_*.log`)

| Model / Control (`<= 8.00 MB` Cap) | Exact Size | **Cal BPB** | `nat96` BPB | Stage-1 `Cls` | Stage-2 `Wrd` | **Top-1** | **Top-3** | CPU Decode |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Flat L1 Base (`v19` P1+P2, Frozen L1) | `4.00 MB` | `1.769` | `1.769` | `1.246` | `0.523` | `25.68%` | `38.86%` | `20.2–28.3 µs/tok` |
| Flat L1 Pass-1 Only | `8.00 MB` | `1.745` | `1.749` | `1.235` | `0.510` | `26.09%` | `39.34%` | `23.1–25.1 µs/tok` |
| **Flat L1 Joint `v19` (Primary Baseline)** | **`8.00 MB`** | **`1.744`** | `1.751` | `1.232` | `0.512` | `25.68%` | `39.46%` | `23.4–25.4 µs/tok` |
| **Flat Surface-Residual Ctrl (`4+4 MB`, Same Engine)** | **`8.00 MB`** | **`1.743`** | **`1.743`** | **`1.230`** | `0.512` | **`26.38%`** | **`39.81%`** | `40.3–43.6 µs/tok` |
| Pure Vertical L2-Only (`4+4 MB`, NO L1 Logits) | `8.00 MB` | `2.046` | `2.065` | `1.322` | `0.725` | `18.52%` | `29.36%` | `24.2 µs/tok` |
| Stacked L1 → L2 Same-Step Only (`E0`, Zero Surface) | `7.39 MB` | `1.745` | `1.754` | `1.234` | `0.511` | `25.74%` | `38.97%` | `33.5–38.4 µs/tok` |
| **Stacked L1 → L2 Temporal Depth (`E1`, Zero Surface)** | **`8.00 MB`** | **`1.742`** | `1.753` | **`1.230`** | `0.512` | `25.88%` | `39.27%` | `54.8 µs/tok` |
| **Stacked L1 → L2 Full Vertical (`F`, +`Z_roll`)** | **`8.00 MB`** | **`1.743`** | `1.755` | `1.233` | **`0.510`** | `25.73%` | `39.00%` | `57.2–58.9 µs/tok` |
| *Asymptotic Ceiling:* Full Unpruned L1 Standalone | `103.79 MB` | `1.725` | `1.733` | `1.223` | `0.503` | `26.28%` | `39.72%` | `18.9 µs/tok` |
| *Asymptotic Ceiling:* Full Unpruned L1 + Vertical L2 | `125.44 MB` | `1.725` | `1.752` | `1.227` | **`0.498`** | `26.07%` | `39.35%` | `43.1 µs/tok` |

### 2. Compositional, Hijacking, Paraphrase & 50-Article Rollout Diagnostics (`logs/v24_eval.log`)

- **Compositional & Hijacking Slices (`Val-100KB`, Cal BPB)**: `Stacked F (4+4 MB)` edged `Flat L1 Joint (8.00 MB)` on Top-10 Freq Prev-Tok Hijacking (`1.683` vs `1.696`, `-0.013` BPB) and Unseen Trigrams (`1.815` vs `1.817`, `-0.003`), but `Flat Surface-Residual (4+4 MB)` matched/beat it (`1.684` and `1.811`), while `Stacked F` lost to `Flat 8M` on Local-vs-Ctx Clash (`1.817` vs `1.808`), Post-Surprise Recovery (`1.790` vs `1.784`), and Unseen Bigrams (`1.872` vs `1.870`).
- **200-Context Unsupervised Paraphrase Swap Probe (Unseen Surface Bigrams)**: `Flat 8M` degraded `+0.086` (`1.789 → 1.875`), whereas `Stacked E0` (`+0.111`, `1.806 → 1.917`) and `Stacked F` (`+0.111`, `1.794 → 1.906`, `+0.030` BPB worse) degraded **more** — hard discrete L1 winner codes (`p1/p2/q1`, `zA0`) flip discontinuously under synonym swaps.
- **50 Held-Out 80-Token Live Causal Rollouts (`K=4` Int-Sharp)**: `Stacked F` cut `4g-Loop` (`52.0% → 36.0%`), raised diversity (`Dist2/3: 83.9/94.6% → 85.6/96.8%`), and trimmed topic drift (`-5.4% → -4.8%`), but unfiltered verbatim rollouts (`#0, #10, #25`) still broke down syntactically after ~10–15 tokens.
- **Honest Wall #4 Verdict — NO-GO (Informative Falsification)**:
  - **What Failed**: Frozen unsupervised Popcount L1 latents tied equal-byte `Flat Surface-Residual (4+4 MB)` on BPB (`1.742–1.743` vs `1.743`), trailed it on Top-1 (`25.73%–25.88%` vs `26.38%`), yielded `0.000` net BPB on unpruned `103.79 MB` L1 (`1.725 → 1.725`), degraded paraphrase stability (`+0.111` vs `+0.086`), and failed to eliminate free-form rollout drift. Without a top-down local credit-assignment signal, frozen L1 allocates its latent bits to reconstruct frequent local co-activations rather than structural/syntactic state needed by L2.
  - **What Worked**: Non-linear Stage-2 gating over competing candidates (`w1 ∧ w2`, `w1 ∧ dyn1`) beat even unpruned `103.79 MB` L1 (`Wrd: 0.503 → 0.498`, `-0.005` BPB), and `Z_roll` reduced `K=4` repetition loops by `-16%`. This directly motivates testing **L2-error-driven local credit assignment into non-frozen multi-hot L1** (`v25`).

## v25 Option-A Kill-Test: Pure-Integer Backprop-Free Multi-Layer Local Credit Assignment — **DECISIVE GO** ([`tsetlin_v25_credit_kernel.c`](tsetlin_v25_credit_kernel.c), [`tsetlin_lm_v25_credit_assignment.py`](tsetlin_lm_v25_credit_assignment.py))

Directly fixes **both `v24` Wall #4 failure modes** in a single generic zero-float C99 engine (**0 floating-point instructions** across both training and bit-exact `int8` inference verified via mnemonic-column `objdump -d`, **0 BPTT**, **0 task-specific stack/agreement registers**, **0 hardcoded bracket ASCII or English word lists**, **100% uniform causal next-token LM loss `loss_w = 1`** on every token):

- **No Frozen L1 (`Int-eProp` + `Int-TP` / `Int-DFA`)**: Top-down pure-integer Boltzmann surprise sends direct discrete local credit from `Out → L2 → L1` (`Int-TP` weight-aligned integer target propagation OR `Int-DFA` fixed random bipolar `B ∈ {-1, 0, +1}` with **zero weight transport**), driving strictly forward-only Q12 Bellec-style eligibility traces (`e_u, e_g`), 16-level shift hold/write gates, pure shift-add `int_tanh_q8`, and pure-integer per-parameter L1-Adam (`EMA(|g|)`, zero floats, zero `sqrt`).
- **No Hard-Argmax Bottleneck**: Passes smooth multi-hot bipolar boolean states (`s1[t] ∈ {-1, +1}^{64}`) into L2 instead of discontinuous argmax winner IDs, tested head-to-head against both `Frozen-L1 → L2` (`v24` control) and `Argmax-L1 → L2 Int-TP` (`v24` bottleneck ablation) plus matched FP32 full-BPTT `GRU (H=64)` and `Causal Transformer (2L/4H, d=64)`.

### 1. Nested Subject-Verb Agreement Across Arbitrary Distractors (`Nested-SVA`, [`logs/v25_sva.log`](logs/v25_sva.log))
*Train: `10,000` sents (`101,512` toks), `d<=2` PP chains + `d_in<=1` Relative Clauses (seen nouns only, `V=136`, `N_in=312` generic char-suffix/length multi-hot feats). Eval: `OOD d=3..4` (`16–28` toks), `Nested-Rel` (inner + matrix verb after popping back), Zero-Shot `OOD-Noun+d2` (100% unseen nouns + nested relative clauses + distractors), and 500-pair Paraphrase Swap.*

| Model | Size | ID-Attr | OOD-d3/4 | Rel In / Mat / Both | **OOD-Noun+d2** | ParaΔ (`H1-Sim`) | Decode |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0. Flat Local Boltzmann (W=6)` | `544.3 KB` | `51.2%` | `50.0%` | `52.8 / 68.4 / 36.6%` | `33.6%` | `+4.2%` | `1.50 µs` |
| `1. Frozen-L1 → L2` (`v24` Control) | `60.1 KB` | `51.0%` | `44.6%` | `55.0 / 67.8 / 38.4%` | `33.6%` | `+0.4%` (`73.5%`) | `4.30 µs` |
| `2. Argmax-L1 → L2 Int-TP` (`v24` Bottl.) | `60.1 KB` | `50.4%` | `51.2%` | `50.6 / 94.2 / 47.2%` | `33.2%` | `-0.4%` (`96.1%`) | `2.22 µs` |
| `3. v25 1L Multi-Hot Int-DFA` (Fixed `B`) | `56.0 KB` | `87.0%` | `82.0%` | `97.0 / 96.2 / 93.6%` | `64.4%` | `-0.6%` (`71.9%`) | `2.67 µs` |
| **`4. v25 1L Multi-Hot Int-TP` (Int-eProp)** | **`56.0 KB`** | **`99.6%`** | **`98.8%`** | **`100.0 / 99.6 / 99.6%`** | **`75.0%`** | **`+0.2%` (`91.9%`)** | **`2.88 µs`** |
| `5. v25 2L Vert Int-DFA` (Fixed `B`, `L1→L2`) | `72.3 KB` | `91.6%` | `85.8%` | `94.4 / 93.2 / 89.2%` | `66.6%` | `+0.4%` (`67.9%`) | `7.51 µs` |
| **`6a. v25 2L Vert FF-L2 Int-TP` (`L1→L2`)** | **`60.1 KB`** | **`99.6%`** | **`99.0%`** | **`99.8 / 99.0 / 98.8%`** | **`82.6%`** | **`+0.6%` (`88.7%`)** | **`4.64 µs`** |
| `6b. v25 2L Vert Rec-L2 Int-TP` (2-Stk) | `72.3 KB` | `98.8%` | `93.0%` | `99.6 / 99.0 / 98.8%` | `43.0%` | `-0.6%` (`86.6%`) | `7.06 µs` |
| `7a. FP32 GRU (H=64, Full BPTT)` | `210.3 KB` | `100.0%` | `100.0%` | `99.6 / 100.0 / 99.6%` | `42.0%` | `+0.0%` | — |
| `7b. FP32 Transformer (2L/4H, BPTT)` | `398.8 KB` | `100.0%` | `99.6%` | `100.0 / 99.4 / 99.4%` | `61.4%` | `+0.2%` | — |

### 2. Dyck-2 Nested Brackets With Variable Fillers — ZERO Explicit Stack ([`logs/v25_dyck2.log`](logs/v25_dyck2.log))
*Train: `8,000` seqs (`128,406` toks), `D<=3`, `0..2` fillers. Eval: ID (`D>=2` mixed & span `>=8`), `OOD-Len` (`0..4` fillers, avg span `7.3`), and unseen `OOD-Depth` (`D=4..5`, `3,542` closers).*

| Model | Size | ID All / Deep / L>=8 | **OOD-Len All / Deep** | **OOD-D45 All / Deep** | Decode |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `0. Flat Local Boltzmann (W=6)` | `36.0 KB` | `88.7 / 93.2 / 71.3%` | `71.6 / 73.3%` | `83.5 / 85.5%` | `1.20 µs` |
| `1. Frozen-L1 → L2` (`v24` Control) | `14.1 KB` | `78.9 / 74.8 / 69.3%` | `69.9 / 64.3%` | `71.5 / 69.7%` | `3.96 µs` |
| `2. Argmax-L1 → L2 Int-TP` (`v24` Bottl.) | `14.1 KB` | `84.3 / 89.2 / 65.4%` | `83.8 / 89.1%` | `76.7 / 77.8%` | `1.79 µs` |
| **`3. v25 1L Multi-Hot Int-DFA` (Fixed `B`)** | **`10.0 KB`** | **`97.4 / 96.4 / 93.9%`** | **`95.1 / 93.8%`** | **`89.6 / 88.3%`** | **`2.49 µs`** |
| **`4. v25 1L Multi-Hot Int-TP` (Int-eProp)** | **`10.0 KB`** | **`98.2 / 97.2 / 95.4%`** | **`96.5 / 95.3%`** | **`89.2 / 87.6%`** | **`2.44 µs`** |
| `5. v25 2L Vert Int-DFA` (Fixed `B`, `L1→L2`) | `26.2 KB` | `96.1 / 95.7 / 91.9%` | `93.9 / 93.8%` | `85.2 / 83.7%` | `7.32 µs` |
| `6a. v25 2L Vert FF-L2 Int-TP` (`L1→L2`) | `14.1 KB` | `92.0 / 92.8 / 79.6%` | `92.2 / 93.8%` | `84.4 / 84.2%` | `4.34 µs` |
| `6b. v25 2L Vert Rec-L2 Int-TP` (2-Stk) | `26.2 KB` | `95.9 / 95.5 / 89.6%` | `93.2 / 93.6%` | `87.8 / 87.5%` | `7.19 µs` |
| `7a. FP32 GRU (H=64, Full BPTT)` | `102.3 KB` | `100.0 / 100.0 / 100.0%` | `100.0 / 100.0%` | `92.8 / 94.7%` | — |
| `7b. FP32 Transformer (2L/4H, BPTT)` | `290.8 KB` | `99.7 / 99.6 / 98.7%` | `95.2 / 95.8%` | `88.5 / 87.1%` | — |

```text
Emergent Single-Bit L1 Boolean Circuits (Zero Role/Stack Supervision — 100% Uniform Causal LM Loss):
  Nested-SVA (`Nested-Rel`):
    1. Frozen-L1 -> L2 (v24 Control):       In-Rel-Mode=69.9% | Outer-Subj@Matrix=64.0% | Inner-Subj@Inner=56.8%
    2. Argmax-L1 -> L2 Int-TP (v24 Bottl.): In-Rel-Mode=87.3% | Outer-Subj@Matrix=80.4% | Inner-Subj@Inner=55.4%
    4. v25 1L Multi-Hot Int-TP (Int-eProp): In-Rel-Mode=99.8% (h1[8]-)  | Outer-Subj@Matrix=99.4% (h1[54]+) | Inner-Subj@Inner=100.0% (h1[29]+)
    6a. v25 2L Vert FF-L2 Int-TP (L1->L2):  In-Rel-Mode=97.9% (h1[23]-) | Outer-Subj@Matrix=96.6% (h1[44]+) | Inner-Subj@Inner=95.4% (h1[44]-)
  Dyck-2 ID (ZERO Explicit Stack):
    1. Frozen-L1 -> L2 (v24 Control):       Top-of-Stack ')' vs ']'=62.9% | Stack-Depth>=2=60.3%
    3. v25 1L Multi-Hot Int-DFA (Fixed B):  Top-of-Stack ')' vs ']'=86.9% (h1[5]-)  | Stack-Depth>=2=73.7% (h1[45]-)
    4. v25 1L Multi-Hot Int-TP (Int-eProp): Top-of-Stack ')' vs ']'=93.4% (h1[60]+) | Stack-Depth>=2=74.0% (h1[62]-)
[0-FP AUDIT] libtsetlin_v25.so floating-point instructions: 0
```

- **Key Takeaways & Candid Caveats**:
  - **Vertical `L1 → L2` Composition + Zero-Shot Generalization**: `6a. v25 2L Vert FF-L2 Int-TP` (`60.1 KB`, `4.64 µs/tok`, zero surface tokens in L2) jumps `+48.6%` to `+54.4%` over `Frozen-L1` and `Argmax-L1` (`99.6%` ID / `99.0%` OOD-d3/4 / `98.8%` Rel-Both) and wins **`OOD-Noun+d2` at `82.6%`** — beating `210.3 KB` FP32 GRU (`42.0%`) by **`+40.6%`**, `398.8 KB` FP32 Transformer (`61.4%`) by **`+21.2%`**, and `1L Int-TP` (`75.0%`) by **`+7.6%`**.
  - **Beating a 29× Larger FP32 Transformer on Dyck-2 OOD**: With zero explicit stack, `10.0 KB` `1L Int-TP` (`2.44 µs/tok`, `410k tok/s`) beats the `290.8 KB` 2L/4H FP32 Causal Transformer on both `OOD-Len` (`96.5%` vs `95.2%`) and `OOD-Depth D=4..5` (`89.2% / 87.6%` vs `88.5% / 87.1%`), and even zero-weight-transport `Int-DFA` (`B ∈ {-1, 0, +1}`) beats the Transformer on `OOD-Depth` (`89.6% / 88.3%`).
  - **Honest Limits**: `FP32 GRU (Full BPTT)` still leads raw `Dyck-2` (`100.0%` ID/OOD-Len, `92.8% / 94.7%` OOD-D45); `6b` (`2L Rec-L2`) overfit seen nouns on `OOD-Noun+d2` (`43.0%`, mirroring GRU's `42.0%`), while `6a` (`Rec L1 → FF L2`) regularized cleanly; and `v25` proves backprop-free multi-layer boolean representation learning on clean structural depth, setting up `v26` to test open-domain prose scaling (WikiText-2 / TinyStories).

## v26 Open-Domain Prose Bridge: `v20 Unified + v25 Int-eProp + Int-TP` (WikiText-2 `V = 8,192` & TinyStories `BPE-512`)

Tests whether `v25`'s pure-integer, backprop-free recurrent boolean latches (`Int-eProp + Int-TP`, bipolar `{-1, +1}` states, **zero floats at training & inference**, **zero BPTT**) transfer from synthetic structural tasks to real open-domain prose ([`tsetlin_v26_prose_kernel.c`](tsetlin_v26_prose_kernel.c), [`tsetlin_lm_v26_prose_bridge.py`](tsetlin_lm_v26_prose_bridge.py), verbatim logs in [`logs/v26_wt2_full_report.log`](logs/v26_wt2_full_report.log), [`logs/v26_tinystories.log`](logs/v26_tinystories.log), and [`logs/v26_tinystories_p2b.log`](logs/v26_tinystories_p2b.log)):

- **Two Key Scaling Choices for `V = 8,192` Prose**:
  1. **Stage-1 Concept Residual (`V_c = 256`)**: Attaches `Int-eProp + Int-TP` strictly as an additive residual onto frozen `v20` Stage-1 concept logits (where clause scope, punctuation closure, tense, and syntax live), avoiding any `8,192`-way inner bottleneck.
  2. **Multi-Hot Input Codes (`N_in = 256`, `K = 8/256`)**: Feeds `v19/v20`'s distributed multi-hot bit-codes directly into `L1` (`0 B` extra input tables), shrinking the entire recurrent module to **`60.9–145.2 KB`** (`129.0 KB` for `1L H=128`, `113.0 KB` for `6b-Skip: Rec L1 -> [s1 || FF L2]`, `145.2 KB` for `6a: Rec L1 -> FF L2`) and extending zero-shot OOD syntactic generalization to rare words.
- **Strict Equal-Byte Billing & Audits**: Every byte of the `v25` module (`60.9–145.2 KB`) is deducted from `v20`'s sparse budget so totals remain strictly `<= 4.00 MB` and `<= 8.00 MB`, with `0` FP instructions audited across `libtsetlin_v26.so`, `libtsetlin_v20.so`, and `libtsetlin_v19.so`.

### 1. Track 1 — WikiText-2 (`V = 8,192`, `Val-100KB = 25,443` toks / `100,000 B`, Strict Equal-Byte)

| Model (`2.70M` Train Toks, `0` FP, `0` BPTT) | Size | `CalBPB` | `nat96` | `Stage-1 Cls` | `Stage-2 Wrd` | `Causal T1` | `Causal T3` | `Cls T1` | `LIVE µs/tok` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Standalone `v25 1L (H=128)` (no `v20`, Stage-1 only)* | *129.0 KB* | *—* | *—* | *1.401* | *—* | *—* | *—* | *20.09%* | *11.78* |
| *Standalone `v25 6a (H=128)` (no `v20`, Stage-1 only)* | *145.2 KB* | *—* | *—* | *1.440* | *—* | *—* | *—* | *17.73%* | *16.40* |
| `v20 Unified Baseline (4.00 MB)` | `4.00 MB` | `1.729` | `1.732` | `1.217` | `0.512` | `27.61%` | `40.62%` | `30.45%` | `43.45` |
| `v20 (3.86M) + v25 6a (H=64)` | `3.92 MB` | `1.714` | `1.714` | `1.201` | `0.513` | `28.61%` | `41.32%` | `31.56%` | `47.80` |
| `v20 (3.86M) + v25 6b-Skip (96+64)` | `3.97 MB` | `1.714` | `1.714` | `1.201` | `0.513` | `28.50%` | `41.42%` | `31.45%` | `53.02` |
| `v20 (3.86M) + v25 6a (H=128)` | `4.00 MB` | `1.715` | `1.715` | `1.202` | `0.513` | `28.60%` | `41.40%` | `31.59%` | `56.57` |
| **`v20 (3.86M) + v25 1L Int-TP (H=128)`** | **`3.98 MB`** | **`1.708`** | **`1.708`** | **`1.195`** | `0.513` | **`29.01%`** | **`41.62%`** | **`32.03%`** | `53.86` |
| `v20 Unified Baseline (8.00 MB)` | `8.00 MB` | `1.709` | `1.715` | `1.211` | `0.498` | `27.80%` | `40.71%` | `30.47%` | `47.66` |
| `v20 (7.86M) + Frozen-L1 (H=128)` *(ablation)* | `8.00 MB` | `1.702` | `1.708` | `1.203` | `0.498` | `28.19%` | `41.25%` | `30.99%` | `56.85` |
| `v20 (7.86M) + v25 6b-Skip (96+64)` | `7.97 MB` | `1.694` | `1.700` | `1.195` | `0.498` | `28.89%` | `41.76%` | `31.68%` | `55.09` |
| `v20 (7.86M) + v25 6a (H=128)` | `8.00 MB` | `1.694` | `1.699` | `1.195` | `0.498` | `28.83%` | `41.71%` | `31.48%` | `58.18` |
| **`v20 (7.86M) + v25 1L Int-TP (H=128)`** | **`7.98 MB`** | **`1.687`** | **`1.693`** | **`1.189`** | `0.498` | **`29.12%`** | **`41.97%`** | **`31.87%`** | `53.87` |
| `v20 Unified Full Ceiling (67.03 MB)` | `67.03 MB` | `1.688` | `1.697` | `1.199` | `0.489` | `28.23%` | `41.10%` | `30.90%` | `37.06` |
| `v20 Full + v25 6a / 6b-Skip` | `67.17 / 67.14 MB` | `1.679` | `1.688 / 1.690` | `1.190` | `0.489` | `28.77 / 28.92%` | `41.61 / 41.62%` | `31.52 / 31.61%` | `51.80 / 48.28` |
| **`v20 Full + v25 1L Int-TP (H=128)`** | **`67.15 MB`** | **`1.675`** | **`1.684`** | **`1.185`** | `0.489` | **`29.20%`** | **`41.93%`** | **`31.92%`** | `48.19` |

```text
[DIAG 2] Compositional Novelty & Hijacking Slices (8.00 MB Equal-Byte):
  All 6 slices improved vs v20-8M (-0.018 to -0.025 BPB) AND vs Frozen-L1 (-0.008 to -0.020 BPB):
    Unseen/Rare Surface Bigrams (cnt<=2): 1.815 (v20) | 1.810 (FrzL1) -> 1.790 (+1L, -0.025 vs v20 / -0.020 vs FrzL1)
    Unseen Surface Trigrams (cnt==0)    : 1.768 (v20) | 1.761 (FrzL1) -> 1.746 (+1L, -0.022 vs v20 / -0.015 vs FrzL1)
    Zero-Exact-Match Recurring Probe    : 1.987 (v20) | 1.980 (FrzL1) -> 1.966 (+1L, -0.020 vs v20 / -0.014 vs FrzL1)

[DIAG 3] 200-Context Unseen-Bigram Paraphrase-Swap Stability Probe (8.00 MB Equal-Byte):
  v20 Unified Baseline (8.00 MB)       : Orig=1.806 -> Para=1.888 (degrad=+0.082)
  v20(7.86M) + Frozen-L1 H=128 (8.00M) : Orig=1.812 -> Para=1.885 (degrad=+0.074 | H1-Sim=90.5% | vs v20=-0.003)
  v20(7.86M) + v25 1L H=128   (<=8.00M): Orig=1.778 -> Para=1.854 (degrad=+0.076 | H1-Sim=95.8% | vs v20=-0.034)
  v20(7.86M) + v25 6a H=128   (8.00 MB): Orig=1.795 -> Para=1.864 (degrad=+0.069 | H1-Sim=96.7% | vs v20=-0.024)

[DIAG 4] 50 Held-Out 80-Token Live Causal Rollouts (8.00 MB Equal-Byte):
  v20 (K=1 Greedy)      : ParenBal=88% QuoteBal=90% DblFunc=0.59% | TopicRet=42.3%/37.9%
  v20+1L (K=1 Greedy)   : ParenBal=92% QuoteBal=92% DblFunc=0.03% | TopicRet=36.9%/33.3%
  v20 (K=4 Int-Sharp)   : ParenBal=66% QuoteBal=88% DblFunc=0.48% | TopicRet=45.1%/42.5%
  v20+1L (K=4 Int-Sharp): ParenBal=94% QuoteBal=96% DblFunc=0.30% | TopicRet=45.7%/38.0%
[0-FP AUDIT] libtsetlin_v26.so: 0 | libtsetlin_v20.so: 0 | libtsetlin_v19.so: 0 FP instructions
```

### 2. Track 2 — TinyStories Prose Check (`606k` `BPE-512`, `Val-12KB = 4,036` toks / `11,985 B`)

| Model (`0` FP, `0` BPTT) | Size | `Val-12KB BPB` | `nat96` | `Top-1` | `Top-3` | `LIVE µs/tok` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `A. Standalone v25 6a Frozen-L1 (H=128)` *(zero n-grams)* | `241.8 KB` | `2.322` | `2.324` | `12.0%` | `22.0%` | `28.10` |
| `C / D. Standalone v25 6a Int-TP (1H / MH)` *(zero n-grams)* | `241.8 / 177.8 KB` | `1.619 / 1.642` | `1.625 / 1.647` | `29.9 / 30.0%` | `45.4 / 45.8%` | `19.34 / 19.76` |
| `D2. Standalone v25 6b-Skip (96+64, 1H)` *(zero n-grams)* | `201.5 KB` | `1.590` | `1.599` | `30.5%` | `47.1%` | `17.67` |
| **`B. Standalone v25 1L Int-TP (H=128, 1H)` *(ZERO n-grams!)*** | **`225.5 KB`** | **`1.501`** | `1.517` | **`35.2%`** | **`51.5%`** | **`15.53`** (`64.4k tok/s`) |
| *Ref: Ternary-1.58b Gated-DeltaNet (266k, AdamW QAT)* | *139.4 KB* | *1.494* | *—* | *34.7%* | *—* | *5,317* |
| `v12 Trimmed Base (150.0 KB)` | `150.0 KB` | `1.393` | `1.393` | `40.1%` | `56.7%` | — |
| `G. Fused v12(150K) + 6a (H=64, MH, bd=0)` | `227.4 KB` | `1.357` | `1.368` | `40.8%` | `56.6%` | `+8.32` |
| `E. Fused v12(150K) + 1L (H=64, MH, bd=0)` | `223.2 KB` | `1.344` | `1.352` | **`41.4%`** | **`57.7%`** | `+7.78` |
| **`F. Fused v12(150K) + 6b-Skip (64+32, MH, bd=0)`** | **`241.3 KB`** | **`1.337`** | **`1.344`** | `40.9%` | `57.3%` | `+9.88` |

- **Key Takeaways & Candid Limits**:
  - **8.4× Pareto Leap & Zero-N-Gram TinyStories Parity**: On WT2, `7.98 MB` `v20 + v25 1L (129 KB)` beats the `67.03 MB` full unpruned `v20` ceiling on every metric (`1.687` vs `1.688` CalBPB, `1.693` vs `1.697` `nat96`, `1.189` vs `1.199` Stage-1 Cls, `29.12%` vs `28.23%` Top-1, `41.97%` vs `41.10%` Top-3), and on TinyStories standalone `225.5 KB` `v25 1L` (zero n-gram tables) matches backprop-trained Ternary Gated-DeltaNet (`1.501` vs `1.494` BPB, `35.2%` vs `34.7%` Top-1) at **`342×` higher CPU speed**.
  - **Syntactic Closure Solved, Stage-2 Entity Drift Exposed**: On 50 live 80-token WT2 rollouts (`K=4`), `ParenBal` jumped `66% → 94%` (`+28%`), `QuoteBal` jumped `88% → 96%` (`+8%`), and greedy double-function-word glitches dropped `20×` (`0.59% → 0.03%`). However, open-domain **entity/topic coherence** still drifts past ~15–20 tokens (`TopicRet` late-half `42.5% → 38.0%`) because `v25` was attached strictly to Stage-1 (`V_c = 256`), leaving **Stage-2 (`Wrd = 0.498`, within-class word/entity selection)** completely untouched and blind to recurrent state — motivating `v27` (joint Stage-1 + Stage-2 recurrent entity steering).

## v27 Joint Stage-1 + Stage-2 Recurrent Entity Steering (`tsetlin_v27_entity_kernel.c`, `tsetlin_lm_v27_stage2_steering.py`)

Closes the Stage-2 within-class entity drift gap exposed in `v26` while maintaining **zero floats at training & inference** (`0` FP instructions audited across `libtsetlin_v27.so`, `libtsetlin_v26.so`, `libtsetlin_v20.so`, and `libtsetlin_v19.so`), **zero BPTT**, **zero hardcoded dictionaries**, and **strict equal-byte billing** (`<= 4.00 MB` and `<= 8.00 MB`, verbatim report in [`logs/v27_wt2_full_report.log`](logs/v27_wt2_full_report.log)):

- **Block-Diagonal Multi-Timescale Recurrent Banks (`H1 = 256`, `G = 4` banks × `64` bipolar latches)**: Doubles recurrent bit capacity (`128 → 256`) at identical recurrent compute (`4 × 64² = 16,384` ops = `128²`) and `16 KB/matrix` recurrent footprint across fast local syntax (Bank 0), clause/bracket scope (Bank 1), sentence/discourse (Bank 2), and multi-timescale entity/topic persistence (Bank 3).
- **Factorized Joint Stage-1 + Stage-2 Readout & Credit (`W_out_cls [256, 256]` + `W_out_wrd [H_s2, 8192]`)**:
  - `W_out_wrd` sits in class-contiguous slot order reading Bank 3 (`s1[H1 - H_s2 .. H1 - 1]`), running factorized Stage-2 Boltzmann softmax over only `Mc <= 80` candidate words in true class `y_c` during training (~1% compute overhead) and Top-6/Top-8 classes during live causal decode (`+2.7–5.5 µs/tok`).
  - **Sparse Class-Triggered Pure-Integer L1-Adam**: Only updates `W_out_wrd` columns for classes visited in each mini-batch, preventing phantom weight decay on rare entity classes.
  - **Joint Stage-1 + Stage-2 `Int-TP` Credit + Q12 `Int-eProp`**: Drives Bank 3 latches with both Stage-1 syntactic error (`err_c`) and direct Stage-2 within-class entity error (`err_w`).
- **Zero-Table 2-Hash Non-Glue Lexical Entity Bloom (`N_in = 512`, `K = 10` = `8` MH + `2` deterministic lexical hashes)**: Tested head-to-head against Pure Multi-Hot (`N_in = 256`, `K = 8`) at identical byte caps.

### WikiText-2 (`V = 8,192`, `Val-100KB = 25,443` toks / `100,000 B`, Strict Equal-Byte & Ablations)

| Model (`2.70M` Train Toks, `0` FP, `0` BPTT) | Size | `CalBPB` | `nat96` | `Stage-1 Cls` | **`Stage-2 Wrd`** | `Causal T1` | `Causal T3` | `LIVE µs/tok` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v20 Unified Baseline (4.00 MB)` | `4.00 MB` | `1.729` | `1.732` | `1.217` | `0.512` | `27.61%` | `40.62%` | `37.20` |
| `v26 Winner: 1L (128, S1-only) <=4M` | `3.98 MB` | `1.708` | `1.708` | `1.195` | `0.513` | `29.01%` | `41.62%` | `57.78` |
| `v27-Compact S1+S2 (256, H_s2=32, MH)` | `4.00 MB` | `1.699` | `1.699` | `1.199` | `0.499` | `28.90%` | `41.55%` | `59.50` |
| **`v27-Compact S1+S2 (256, H_s2=32, MH+Lex)`** | **`4.00 MB`** | **`1.695`** | **`1.696`** | **`1.197`** | **`0.498`** | `28.80%` | `41.56%` | `60.70` |
| `v20 Unified Baseline (8.00 MB)` | `8.00 MB` | `1.709` | `1.715` | `1.211` | `0.498` | `27.80%` | `40.71%` | `51.68` |
| `v27-A Frozen-L1 (256, S1+S2, MH)` *(ablation)* | `8.00 MB` | `1.706` | `1.711` | `1.206` | `0.501` | `28.22%` | `40.97%` | `77.21` |
| `v27-B S1-Only Scale (256, H_s2=0, MH)` *(ablation)* | `8.00 MB` | `1.689` | `1.695` | `1.191` | `0.499` | `28.87%` | `41.82%` | `71.21` |
| `v26 Winner: 1L (128, S1-only) <=8M` | `7.98 MB` | `1.687` | `1.693` | `1.189` | `0.498` | `29.12%` | `41.97%` | `68.49` |
| `v27-C Joint S1+S2 (256, H_s2=64, MH)` | `8.00 MB` | `1.677` | `1.682` | `1.190` | `0.487` | **`29.11%`** | `41.84%` | `70.00` |
| **`v27-D Joint S1+S2 (256, H_s2=64, MH+Lex)`** | **`8.00 MB`** | **`1.674`** | **`1.679`** | **`1.188`** | **`0.486`** | `29.08%` | `41.85%` | `77.07` |
| `v20 Unified Full Ceiling (67.03 MB)` | `67.03 MB` | `1.688` | `1.697` | `1.199` | `0.489` | `28.23%` | `41.10%` | `37.65` |
| `v26 Full + 1L (128, S1-only)` | `67.15 MB` | `1.675` | `1.684` | `1.185` | `0.489` | `29.20%` | `41.93%` | `48.98` |
| `v27 Full + Joint S1+S2 (256, MH)` | `67.76 MB` | `1.668` | `1.678` | `1.185` | `0.484` | **`29.27%`** | `41.87%` | `62.84` |
| **`v27 Full + Joint S1+S2 (256, MH+Lex)`** | **`67.89 MB`** | **`1.666`** | **`1.676`** | **`1.184`** | **`0.482`** | `29.25%` | `41.89%` | `61.72` |

```text
[DIAG 2] Compositional Novelty & Recurring Entity Slices (Strict 8.00 MB Equal-Byte):
  All 6 slices beat v26 (-0.011 to -0.033 BPB), led by long-range entity recurrence:
    Zero-Exact-Match Recurring Probe (3,450 toks): 1.987 (v20) | 1.966 (v26 & S1-256) -> 1.933 (v27-D, -0.033 vs v26)
    Unseen/Rare Surface Bigrams (cnt<=2)         : 1.815 (v20) | 1.790 (v26)          -> 1.772 (v27-D, -0.017 vs v26)
    Unseen Surface Trigrams (cnt==0)             : 1.768 (v20) | 1.746 (v26)          -> 1.731 (v27-D, -0.015 vs v26)

[DIAG 3] 200-Context Unseen-Bigram Paraphrase-Swap Stability Probe (Strict 8.00 MB Equal-Byte):
  v20 Unified Baseline (8.00 MB)       : Orig=1.806 -> Para=1.888 (degrad=+0.082)
  v26 Winner 1L(128, S1-only) (7.98 MB): Orig=1.778 -> Para=1.854 (degrad=+0.076 | H1-Sim=95.8% | vs v20=-0.034)
  v27-C Joint S1+S2 Pure-MH   (8.00 MB): Orig=1.754 -> Para=1.826 (degrad=+0.073 | H1-Sim=94.5% | vs v20=-0.062)
  v27-D Joint S1+S2 MH+Lex    (8.00 MB): Orig=1.754 -> Para=1.814 (degrad=+0.061 | H1-Sim=93.9% | vs v20=-0.074)

[DIAG 4] 50 Held-Out 80-Token Live Causal Rollouts (Strict 8.00 MB Equal-Byte, K=4 Int-Sharp):
  v20 Unified (8.00 MB)         : 4g-Loop=62.0% | Dist2/3=82.5/93.9% | TopicRet=45.1%/42.5% | Paren=66% Quote=88% DblFunc=0.48%
  v26 1L(128) S1-Only (7.98 MB) : 4g-Loop=64.0% | Dist2/3=81.3/94.0% | TopicRet=45.7%/38.0% | Paren=94% Quote=96% DblFunc=0.30%
  v27-D Joint MH+Lex  (8.00 MB) : 4g-Loop=84.0% | Dist2/3=73.4/90.1% | TopicRet=48.8%/41.4% | Paren=90% Quote=94% DblFunc=0.16%

Classic Prompt #3 (' The album was released', 48 toks, K=4, Strict 8.00 MB):
  v26 (7.98 MB)   -> by the United Nations and the other five @-@ year run in the 2003 2007 . / A third @-@ United States on June 22 , 2003 , the 2010 FIFA World Cups ...
  v27-D (8.00 MB) -> in Japan in Germany , and was the first time an album of the soundtrack , and the song was written by series creator and executive producer . The album features a single song in Germany , and was the third release of the album , and that
[0-FP AUDIT] libtsetlin_v27.so: 0 | libtsetlin_v26.so: 0 | libtsetlin_v20.so: 0 | libtsetlin_v19.so: 0 FP instructions
```

- **Key Takeaways & Candid Limits**:
  - **Causal Proof of Joint Stage-2 Credit**: `v27-A Frozen-L1` (`train_l1=0`) fails to steer Stage 2 (`Wrd = 0.501`, worse than `0.499` base), and `v27-B S1-Only Scale` (`H1=256`, `H_s2=0`) stalls at `1.689` (`Wrd = 0.499`). Enabling Joint Stage-1+2 `Int-eProp + Int-TP` slashes `Wrd` to `0.487` (`Pure-MH`) and **`0.486` (`MH+Lex`)**, cutting `-0.032 BPB` vs Frozen-L1 and `-0.015 BPB` vs S1-Only at equal bytes.
  - **8.4×–16.8× Pareto Jump**: `4.00 MB` `v27-Compact` (`1.695`, `nat96=1.696`) beats `8.00 MB` `v20` (`1.709`) at half the size and edges `67.03 MB` Full `v20` on `nat96`/`Cls`/`T1`/`T3` at `16.8×` smaller size; `8.00 MB` `v27-D` (`1.674`, `nat96=1.679`) beats `67.15 MB` Full `v26` (`1.675`, `nat96=1.684`) at `8.4×` smaller size; and `Full + v27` hits **`1.666` CalBPB** (`Wrd = 0.482`, `29.25%` T1, `61.7 µs/tok`).
  - **Entity Recovery + Paraphrase Buffering**: `v27-D` recovered `TopicRet` by `+3.1% / +3.4%` (`48.8% / 41.4%` vs `v26`'s `45.7% / 38.0%`) while preserving `ParenBal = 90%`, `QuoteBal = 94%`, cutting `DblFunc` to `0.16%`, and achieving the lowest paraphrase degradation (`+0.061` vs `v20`'s `+0.082`).
  - **Honest Limits**: Under the matched `K=4` `p²` sharp sampler (`12`-token content-only recency window), sharper 256-latch slow-gate recurrence raised `4g-Loop` from `64% → 84%` (`Dist2/3 = 73.4/90.1%`), and on unfiltered rare-entity prompts (`"gammarus"`, `"Air Commodore Plans"`) the `2.7M`-token WT2 Bank-3 latches still drift toward frequent corpus topics (`song`, `storm`, `year`) — highlighting dynamic read/write working memory and larger pretraining corpora as the next frontiers.

## v28 Wall-3 Scaling Stack: Bounded-RAM Streaming CMS + Warp-Per-Document CUDA Trainer ([`v28_scaling/`](v28_scaling/))

Production pure-integer scaling infrastructure to test **Wall #3 (`50 MB → 250 MB → 1 GB+`)** at matched **`16 MB` and `64 MB`** byte budgets against GPU-trained modern neural controls (`RoPE + SwiGLU` Causal Transformer & `Gated-DeltaNet` SSM) on identical lossless `WordBoundaryBPE-8192` shards and strictly disjoint `Val-100KB` / `Val-500KB` splits (verbatim CPU audit in [`logs/v28_cpu_prefilter_verify.log`](logs/v28_cpu_prefilter_verify.log); full quickstart in [`v28_scaling/README.md`](v28_scaling/README.md)):

- **Shared Pure-Integer Math (`v28_scaling/v28_integer_math.h`)**: Single `__host__ __device__` header compiling identically under C99 (`gcc`) and CUDA (`nvcc`), audited bit-exact (**`max_abs_diff = 0`** across all `65,535` signed `int32` inputs `[-32767..+32767]`).
- **Bounded-RAM Streaming Count-Min Sketch Front-End (`v28_scaling/v28_stream_prefilter.c`)**: Multi-core OpenMP 2-pass `d=4` saturating `uint16` CMS (`<= 2 GB` RAM even at `1 GB+` corpus) + 64-shard exact hash verification + parallel `O(1)` open-addressed shard mapper (`4.82M tok/s` on 2 CPU cores):
  - **Zero-FP Binary Audit (`objdump -d`)**: **`0` floating-point instructions** (`-O3 -march=native -fopenmp -Wall -Wextra -Werror`).
  - **100% Bit-Exact Discovery Parity**: Verified **`missed_above_tie = 0`** and **`exact_cnt_diff = 0`** across all 14 Stage-1 tiers (`287,745` WT2 clauses; `421,795` WT103 `50 MB` clauses / `176.7M` emitted keys) and all 9 Stage-2 tiers (`524,103` WT2 clauses).
- **Pure-Integer Warp-Per-Document CUDA Trainer (`v28_scaling/v28_cuda_trainer.cu`)**: Complete GPU port of `v20 + v27` (`__popcll` 4-head attention, warp-per-token `v20` Pass 1 with 32-clause shared-memory hot stopword coalescing, dense/CSR Stage-1+2 base extractor, and 1-block / 4-warp per document `v27` joint `Int-eProp + Int-TP` with associative `int32` `atomicAdd` + `int64` Q4 EMA L1-Adam for **bit-exact `max_abs_diff == 0` CPU↔GPU parity**). Clean `ctypes` `extern "C"` ABI (zero PyTorch C++ ABI dependency), `< 4 GB` VRAM via `4M`-token shards, `0` `float`/`double` types, clean under strict `g++ -std=c++17 -Wall -Wextra -Werror` across host / `sm_89` / `sm_120`.
- **Matched Neural Scaling Controls (`v28_scaling/v28_scaling_law_suite.py`)**: Verified strictly `<= 16.00 MB` & `<= 64.00 MB` in both `bf16` (`8.35M` / `33.1M–33.4M` params) and `int8` (`16.6M–16.7M` / `66.6M–66.9M` params) for `MatchedRoPETransformerLM` and `MatchedGatedDeltaNetLM`, with automated `50m → 250m → 1g` power-law slope (`α`) reporting.

### Initial `v28` FineWeb-Edu `50 MB → 250 MB → 1 GB` 3-Way Baseline ([`logs/v28_fineweb_scaling_report.log`](logs/v28_fineweb_scaling_report.log))
*(Measured on identical lossless `WordBoundaryBPE-8192` shards: `50m` = `13.06M` toks, `250m` = `63.96M` toks, `1g` = `254.16M` toks; `Val-100KB` = `24,894` toks, `Val-500KB` = `126,987` toks)*:

| Budget | Model | `50m` Val-100KB / 500KB | `250m` Val-100KB / 500KB | **`1g` Val-100KB / 500KB (`T1`)** | Slope `α` (`50m→1g` Δ500KB) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`16 MB`** | `transformer_bf16` (`15.94 MB`) | `1.5342` / `1.5594` | `1.3957` / `1.4295` | **`1.2617` / `1.2949`** (`35.31%`) | `+0.0624` (`-0.2645`) |
| **`16 MB`** | `deltanet_bf16` (`15.92 MB`) | `1.5777` / `1.6031` | `1.4803` / `1.5082` | **`1.2836` / `1.3138`** (`34.11%`) | **`+0.0663`** (`-0.2893`) |
| **`16 MB`** | `tsetlin_v20_v27` *(v28 Hogwild)* | `1.8211` / `1.8499` | `1.7979` / `1.8216` | `1.8455` / `1.8698` (`17.50%`) | `-0.0033` (`+0.0199`) |
| **`16 MB`** | **`tsetlin_v29_1`** (`15.99 MB`, 95% n-gram) | `1.7335` / `1.7600` | `1.8081` / `1.8403` | `1.7980` / `1.8296` (`20.17%`) | `-0.0134` (`+0.0696`) |
| **`64 MB`** | `transformer_bf16` (`63.65 MB`) | `1.4776` / `1.5033` | `1.3147` / `1.3486` | **`1.1482` / `1.1808`** (`38.87%`) | `+0.0810` (`-0.3225`) |
| **`64 MB`** | `deltanet_bf16` (`63.17 MB`) | `1.5115` / `1.5403` | `1.3617` / `1.3897` | **`1.1576` / `1.1909`** (`38.24%`) | **`+0.0861`** (`-0.3494`) |
| **`64 MB`** | `tsetlin_v20_v27` *(v28 Hogwild)* | `1.7913` / `1.8192` | `1.7261` / `1.7506` | `1.7182` / `1.7384` (`20.91%`) | `+0.0155` (`-0.0808`) |
| **`64 MB`** | **`tsetlin_v29_1`** (`62.24 MB`, 95% n-gram) | **`1.7028`** / `1.7298` | `1.7184` / `1.7490` | **`1.6143` / `1.6400`** (`25.18%`) | `+0.0173` (`-0.0898`) |
| **Full** | `tsetlin_v20_v27` (`112 / 181 / 246 MB`) | `1.7881` / `1.8152` | `1.7203` / `1.7443` | `1.6999` / `1.7194` (`21.54%`) | — (`-0.0958`) |
| **Full** | **`tsetlin_v29_1`** (`106 / 168 / 239 MB`) | **`1.6902`** / `1.7184` | `1.7158` / `1.7451` | **`1.6083` / `1.6321`** (`25.65%`) | — (`-0.0863`) |

## v29 Compositional Upgrades & Hogwild-Free GPU Scaling Engine ([`tsetlin_v29_deep_kernel.c`](tsetlin_v29_deep_kernel.c), [`tsetlin_lm_v29_compositional.py`](tsetlin_lm_v29_compositional.py), [`v29_hogwild_proof.c`](v29_hogwild_proof.c), [`v28_scaling/`](v28_scaling/))

Diagnosed all six root causes behind `v28`'s initial `50m → 250m → 1g` FineWeb-Edu gap (`1.700–1.846 BPB` vs `1.148–1.262` `RoPE-Transformer`), invented and strictly ablated pure-integer architectural upgrades (**zero floats, zero backpropagation/BPTT, zero hardcoded English dictionaries**), and ported every proven winner into `v28_scaling/` with **100% reuse of cached `v28_data/`** and **5-way bit-exact CPU↔GPU parity (`max_abs_diff == 0`)**:

### 1. Pass-1 Hogwild Diagnosis & Synchronous Mini-Batch Fix Proof ([`v29_hogwild_proof.c`](v29_hogwild_proof.c), [`logs/v29_hogwild_fix_proof.log`](logs/v29_hogwild_fix_proof.log))
*(WikiText-2 Stage-1, `600k` train toks, `215,555` clauses, `Val-100KB` — isolating why `v28`'s `WAVE=65536` Hogwild GPU Pass-1 blew up `bias_cls` & hot clauses without L1 shrinkage or masked recalibration)*:

| Pass-1 Training Rule | Full `ClsBPB` (`nat96`) | Full `T1` | Saturated `bias_cls` | Pruned `ClsBPB` (`T1`) |
| :--- | :---: | :---: | :---: | :---: |
| `v28` Hogwild (`WAVE=65536`, no L1) | `2.7126` (`5.3527`) | `12.65%` | `81 / 256` | `2.7140` (`12.47%`, `0.90M` nnz) |
| Exact Sequential (`WAVE=1`, `L1=2`) | `1.3658` (`1.3749`) | `22.54%` | `1 / 256` | `1.3739` (`22.33%`, `0.68M` nnz) |
| **`v29` Fixed Mini-Batch (`WAVE=4096`, `L1=2`)** | **`1.3488` (`1.3488`)** | **`23.36%`** | **`0 / 256`** | `1.3625` (`23.25%`, `0.58M` nnz) |
| **`+ 1-Ep Masked Recalibration (0 extra B)`** | — | — | — | **`1.3573` (`23.50%`, `0.58M` nnz)** |

- Unbiased Q8 wave averaging on `bias`, `W_mh`, `W_st`, and the top-4096 hot clauses (`WAVE=4096`, `L1=[2,2,1]`) eliminates `v28`'s `+1.36 BPB` Hogwild oscillation, **beats exact sequential `WAVE=1` by `-0.0170` BPB / `+0.82%` Top-1** while remaining GPU-parallel, and 1-epoch masked recalibration lifts pruned Top-1 (`23.50%`) *above* unpruned at `35%` fewer nonzeros.

### 2. Controlled `v29` Compositional Ablation Matrix (`WikiText-2`, `V = 8,192`, `Val-100KB`, `0` FP Audited)
*(All kernels verified `FP_COUNT = 0` via `objdump -d` and bit-exact `max_abs_diff = 0` vs `v27` on `v29-Ref`; verbatim logs in [`logs/v29_wt2_400k_solo_p1.log`](logs/v29_wt2_400k_solo_p1.log), [`logs/v29_wt2_400k_solo_p2.log`](logs/v29_wt2_400k_solo_p2.log), [`logs/v29_wt2_400k_fused.log`](logs/v29_wt2_400k_fused.log), [`logs/v29_wt2_full_q4.log`](logs/v29_wt2_full_q4.log), [`logs/v29_wt2_full_q4_tok.log`](logs/v29_wt2_full_q4_tok.log))*:

| Regime & Model (2 Epochs, Symmetric `int64` L1-Adam) | Module MB | **Val-100KB CalBPB** | `Cls + Wrd` | `nat96` | `ExactT1` / `ClsT1` | Decode (`µs/tok`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **400k Solo (0 clauses!)** `Solo-Ref` (`v27-D` bipolar L1) | `0.86 MB` | `2.1637` | `1.4174 + 0.7464` | `2.1637` | `14.51%` / `18.75%` | `20.0` |
| **400k Solo (0 clauses!)** **`Solo-Q4` (Sparse signed `int4` L1)** | **`0.86 MB`** | **`2.1103`** (`-0.0534`) | `1.4013 + 0.7090` | `2.1103` | `15.32%` / `19.48%` | **`18.3`** *(faster!)* |
| **400k Solo (0 clauses!)** **`Solo-Q4+Tok` (`+int8 TokEmb`)** | `2.89 MB` | **`2.0612`** (`-0.1025`) | `1.3675 + 0.6937` | `2.0612` | **`16.30%`** / `20.71%` | `18.9` |
| **400k Solo (0 clauses!)** **`Solo-Q4+Tok+Delta` (`+8 KB` SRAM)** | `2.95 MB` | **`2.0546`** (`-0.1091`) | `1.3640 + 0.6906` | `2.0546` | `16.26%` / **`20.72%`** | `30.8` |
| **400k Solo (0 clauses!)** **`Solo-Q4+Tok+S2w128` (`H1_s2=128`)** | `3.39 MB` | **`2.0537`** (`-0.1100`) | `1.3717 + 0.6820` | `2.0537` | `16.07%` / `20.47%` | `20.7` |
| **400k Solo (0 clauses!)** `Solo-Q4+Tok+L2q4` *(negative result)* | `4.08 MB` | `2.0969` (`+0.0357` vs Q4+Tok) | `1.3908 + 0.7060` | `2.0969` | `15.40%` / `19.81%` | `43.7` *(dropped)* |
| **Full `2.70M` Fused** `v20 Full Frozen` (Baseline, `67.03 MB`) | `0.00 MB` | `1.6876` | `1.1985 + 0.4891` | `1.6974` | `26.90%` / `30.90%` | — |
| **Full `2.70M` Fused** `v27-D Full` (`67.89 MB`, bipolar L1) | `0.86 MB` | `1.666` (`-0.022`) | `1.184 + 0.482` | `1.676` | — / `31.94%` | `24.1` *(L1+S2)* |
| **Full `2.70M` Fused** **`v29-Q4` (SAME `67.89 MB`, Sparse `int4` L1)** | **`0.86 MB`** | **`1.6580`** (`-0.0296`) | **`1.1801 + 0.4779`** | **`1.6672`** | `27.84%` / `31.97%` | **`18.4`** *(`-24%`)* |
| **Full `2.70M` Fused** **`v29-Q4+Tok` (`+int8 TokEmb`, CUDA winner)** | **`2.89 MB`** | **`1.6531`** (**`-0.0345`**) | **`1.1775 + 0.4757`** | **`1.6625`** | **`28.02%`** / **`32.12%`** | **`19.4`** *(`-20%`)* |

- **Why Sparse Signed `int4` L1 (`s1 = clamp(m1 >> 5, -7, +7)`) Is a Breakthrough**: Exact zero silence (`|m1| < 32 → 0`) eliminates inactive-latch noise and skips zero rows in `O(nnz)` time (making it **20%–24% faster** than bipolar `{-1, +1}`), while removing the discontinuous `binary_ste_gate` cliff in `Int-eProp` — delivering **`-0.0534` BPB in Solo** and **`-0.0080` BPB over `v27-D` on Full WT2 (`1.6580` vs `1.666`) at 0 extra bytes (`0.86 MB`)**.
- **Collision-Free `TokEmb` (`W1_tok_u[V,256] + W1_tok_gb[V,4]`, `+2.03 MB`)**: Eliminates Bloom-hash collisions across the `8,192` vocabulary at `O(1)` lookup cost, pushing Solo down another `-0.0491` BPB (`2.0612`) and setting a new pure-integer WT2 record at **`1.6531` CalBPB** (`-0.0345` vs `v20 Full`, **`+60%` larger residual gain** than `v27-D Full`).
- **Honest Negative Result (Layer-2 `int4` SwiGLU Dropped)**: Adding a 2-hop backprop-free `Int-TP` layer (`H2=256`) degraded Solo by `+0.0357` BPB (`2.0612 → 2.0969`) and Fused (`1.6802 → 1.6808`) at `2.3×` decode latency, so only the proven winners (`WAVE=4096` Pass-1 + L1 + full 133-bit state/5-ch echo + Pass-3 4-head `__popcll` attn + `v29-Q4+Tok` + Hit-Weighted Impact Pruning + 1-ep GPU Masked Recalibration) were ported into `v28_scaling/` (`--arch v29`).

## v30 Deep Local-Loss Compositional Tsetlin + 16-Head Bipolar-Delta Memory & Hardware `__dp4a` CUDA Stack ([`tsetlin_v30_deep_kernel.c`](tsetlin_v30_deep_kernel.c), [`tsetlin_lm_v30_deep.py`](tsetlin_lm_v30_deep.py), [`v28_scaling/v30_delta_mem.h`](v28_scaling/v30_delta_mem.h), [`v28_scaling/v30_cuda_trainer.cu`](v28_scaling/v30_cuda_trainer.cu), [`v28_scaling/v30_scaling_suite.py`](v28_scaling/v30_scaling_suite.py))

Retires the 95% static n-gram layout (which hit an n-gram scaling ceiling of `α = -0.0134` @ `16 MB` and `α = +0.0173` @ `64 MB` in `v29.1`) and dedicates **`100%` (or `90% + 10%` lean top-frequency lexical anchor)** of the `16 MB` / `64 MB` budget directly to wide sparse-`int4` latches, multi-layer local-loss stacking, and a `32 KB` pure-integer Fast-Weight Associative Memory—all with **zero floating-point instructions**, **zero backpropagation/BPTT**, and **hardware `__dp4a` zero-atomic GPU acceleration**:

- **4-Timescale Bank-Gated Leaky `int8` Presynaptic `Int-eProp` (`O(4·H)` traces)**: Groups `G = H/64` intra-bank `64×64` recurrent blocks into `4` data-dependent timescale zones (Fast / Medium / Slow / Doc), shrinking eligibility traces `64×` vs `O(H²)` while keeping exact leaky `int8` traces `z(t) = shr4_round(α·z + (16 - α)·x)` in `[-127, +127]` (`0` slow-bank truncation!) plus a `24`-slot min-weight-evicted `TokEmb` ring buffer.
- **Strictly 1-Hop Multi-Layer Local-Loss Residual Stacking (`n_layers ∈ 1..6`, cross-bank `W_up[H, H]`)**: Supports all three ablatable training regimes (`0 = greedy_freeze`, `1 = simul_cascade`, `2 = simul_joint`) with zero 2-hop credit assignment through `W_up`.
- **16-Head `32 KB` Pure-Integer Bipolar-Delta Fast-Weight Memory ([`v28_scaling/v30_delta_mem.h`](v28_scaling/v30_delta_mem.h))**: `H_mem ∈ {0, 4, 8, 16}` × `32×32` `int16` heads (`0 / 8 / 16 / 32 KB` SRAM) spanning unigram, bigram, trigram, skip-bigram, concept-bigram, and multi-layer learned state keys across 5 decay timescales (`15/16..255/256`), `4` independent balanced 16-bit codebooks (cutting crosstalk up to `4×` at 0 extra SRAM), continuous signed `int4` recall with add/sub-only 16-bit bipolar dot-product scoring, and selectable `delta_mode` (`0 = Hebbian`, `1 = Hard-Delta`, `2 = Hybrid Soft-Delta`).
- **Hardware `__dp4a` Zero-Atomic CUDA Trainer ([`v28_scaling/v30_cuda_trainer.cu`](v28_scaling/v30_cuda_trainer.cu))**: Uses 4× `int8` hardware `__dp4a` for all dense forward matvecs (`W_u_rec`, `W_up`, `W_out_cls`, `W_out_wrd`), exact byte-split `256·__dp4a(a4, hi4) + __dp4a(a4, lo4)` tiled shared-memory GEMMs for `A_up` / `A_out_cls` / `A_u_in` / `A_u_rec` (**`0` global atomics**, proven exact across `391,680` boundary pairs + `200×16,384`-tok random trials), class-/token-bucketed exclusive-block reductions for `A_out_wrd` & `A_tok_u` (**`0` stopword atomic contention**), and register-resident `16`-head Bipolar-Delta state. Verified `0` FP instructions (`objdump -d` on C99) and `0` FP keywords (`HOST`/`sm_89`/`sm_120` strict `-Werror`).

### WikiText-2 CPU Proof-of-Concept Ablations (`400k` Solo Train Toks, `0` N-Gram Clauses, `Val-100KB`, [`logs/v30_wt2_cpu_ablations.log`](logs/v30_wt2_cpu_ablations.log))
*(Pure integer `FP_COUNT = 0`, 2 epochs, exact `v29` solo split where `v29 Solo-Q4+Tok` scored `2.0612` and best `v29 Solo` scored `2.0537`)*:

| Configuration (0 N-Gram Clauses, Solo) | Weights MB | **Val-100KB CalBPB** | `Cls + Wrd` | `nat96` | **Exact T1** | CPU Decode (`µs/tok`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `v30-1L-H256` (`0H`, `0 KB` SRAM) | `2.77 MB` | `2.0892` | `1.3884 + 0.7009` | `2.0894` | `15.60%` | `17.5` |
| `v30-1L-H256` (`4H`, `8 KB` Hybrid-Delta) | `2.77 MB` | `2.0782` (`-0.0110`) | `1.3816 + 0.6966` | `2.0782` | `15.82%` | `33.7` |
| `v30-1L-H256` (`8H`, `16 KB` Hybrid-Delta) | `2.77 MB` | `2.0501` (`-0.0391`) | `1.3650 + 0.6851` | `2.0501` | `17.24%` | `38.0` |
| `v30-1L-H256` (`16H`, `32 KB` Hard-Delta) | `2.77 MB` | `2.0452` (`-0.0440`) | `1.3616 + 0.6836` | `2.0452` | `17.36%` | `58.9` |
| **`v30-1L-H256` (`16H`, `32 KB` Hybrid-Delta)** | **`2.77 MB`** | **`2.0296`** (`-0.0596`) | `1.3531 + 0.6765` | `2.0296` | `18.07%` | `61.3` |
| **`v30-1L-H256` (`16H`, `32 KB` Hebbian)** | **`2.77 MB`** | **`2.0273`** (**`-0.0619`**) | `1.3526 + 0.6747` | `2.0273` | `18.17%` | `61.0` |
| **`v30-1L-Wide` (`H=512, Hs2=256`, `16H`)** | **`6.47 MB`** | **`1.9958`** | `1.3511 + 0.6447` | `1.9988` | `18.01%` | `81.7` |
| `v30-4L-Greed` (`H=256, Hs2=128`, `16H`) | `6.70 MB` | `2.0578` | `1.3733 + 0.6845` | `2.0605` | `17.03%` | `123.1` |
| `v30-4L-Casc` (`H=256, Hs2=128`, `16H`) | `6.70 MB` | `2.0891` | `1.3838 + 0.7053` | `2.0999` | `16.83%` | `125.8` |
| **`v30-4L-Joint` (`H=256, Hs2=128`, `16H`)** | `6.70 MB` | **`2.0169`** | `1.3517 + 0.6652` | `2.0187` | `18.04%` | `117.8` |
| **`v30-2L-Joint` (`H=512, Hs2=128`, `16H`)** | **`6.88 MB`** | **`2.0012`** | **`1.3354`** `+ 0.6658` | `2.0021` | **`18.50%`** | `138.0` |

- **Key Takeaways (WT2 CPU)**: (1) `32 KB` 16-head Fast-Weight Memory cuts **`-0.0619` BPB / `+2.57%` Top-1** at zero extra weight bytes (`nat96 == cal` to 4 decimal places); (2) `simul_joint` beats `greedy_freeze` (`-0.0409`) and `simul_cascade` (`-0.0722`) at equal bytes; (3) `v30-2L-Joint` beats `v30-1L-Wide` on **Stage-1 concept syntax (`-0.0157` BPB: `1.3354` vs `1.3511`) and Exact Top-1 (`+0.49%`: `18.50%` vs `18.01%`)**.

### FineWeb-Edu `50m` (`13.06M` Toks) `<= 16.00 MB` Equal-Byte GPU Ablation Gate ([`logs/v30_gate_50m_fineweb.log`](logs/v30_gate_50m_fineweb.log))

Verified **4/4 bit-exact CPU↔GPU parity (`max_abs_diff = 0` across all 48 weight/M/V tensors & multi-segment streaming eval)** on `sm_120` (`70 SMs`), hitting **`472.7k tok/s`** (`16 MB 1L-Wide`), **`269.7k tok/s`** (`16 MB 2L-Joint`), **`183.9k tok/s`** (`16 MB 4L-Joint`), **`79.2k tok/s`** (`48.7 MB 2L-Joint`), and **`49.2k tok/s`** (`61.9 MB 4L-Joint`) — an order-of-magnitude speedup over `v29.1`'s scalar/atomic GPU loop:

| `v30` FineWeb-Edu `50m` `<= 16 MB` Gate Config | Exact Size | **Val-100KB BPB** (`nat96`) | Cls + Wrd BPB | **Val-500KB BPB** | T1-100K | Train Time (3 ep) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `v30-A 1L-Wide` (`H=1024, Hs2=800`, 16H Hybrid-D, 0 n-grams) | `15.51 MB` | `1.7853` (`1.7887`) | `1.2728 + 0.5126` | `1.8153` | `16.92%` | `99.3s` |
| **`v30-B 2L-Joint` (`H=768, Hs2=480`, 16H Hybrid-D, 0 n-grams)** | **`15.36 MB`** | **`1.7731`** (`1.7741`) | **`1.2599 + 0.5132`** | **`1.8023`** | **`17.45%`** | **`158.3s`** |
| `v30-B 4L-Joint` (`H=512, Hs2=304`, 16H Hybrid-D, 0 n-grams) | `15.58 MB` | `1.7840` (`1.7850`) | `1.2641 + 0.5198` | `1.8139` | `17.25%` | `213.1s` |
| `v30-B 4L-Greed` (`H=512, Hs2=304`, greedy freeze) | `15.58 MB` | `1.8184` (`1.8184`) | `1.2835 + 0.5348` | `1.8512` | `16.39%` | `123.6s` |
| `v30-B 4L-Casc` (`H=512, Hs2=304`, cascade local loss) | `15.58 MB` | `1.8302` (`1.8302`) | `1.2843 + 0.5459` | `1.8580` | `16.19%` | `223.8s` |
| `v30-C  0H` (`0 KB` SRAM, no fast-weight mem, 2L-Joint) | `15.23 MB` | `1.8209` (`1.8215`) | `1.2863 + 0.5345` | `1.8462` | `15.61%` | `136.8s` |
| `v30-C  4H` (`8 KB` Hybrid-Delta, 2L-Joint) | `15.34 MB` | `1.8067` (`1.8075`) | `1.2778 + 0.5289` | `1.8350` | `15.96%` | `140.1s` |
| `v30-C  8H` (`16 KB` Hybrid-Delta, 2L-Joint) | `15.34 MB` | `1.7898` (`1.7907`) | `1.2690 + 0.5208` | `1.8176` | `17.03%` | `141.5s` |
| `v30-C 16H` (`32 KB` Hard-Delta, 2L-Joint) | `15.36 MB` | `1.7829` (`1.7842`) | `1.2652 + 0.5177` | `1.8130` | `17.00%` | `145.2s` |
| `v30-C 16H` (`32 KB` Hebbian ctrl, 2L-Joint) | `15.36 MB` | `1.7786` (`1.7792`) | `1.2614 + 0.5171` | `1.8086` | `17.38%` | `145.2s` |
| `v30-Hyb 90%/10%` (`13.36 MB` v30 + `1.91 MB` 34.9k n-gram anchor) | `15.27 MB` | `1.7921` (`1.7958`) | `1.2734 + 0.5188` | `1.8238` | `17.61%` | `152.6s` |

- **Gate Findings**: (1) **100% Compositional (`0` n-grams) beat 90%/10% Anchor by `-0.0215` BPB** (`1.8023` vs `1.8238`); (2) **Multi-layer `simul_joint` (`2L-Joint` `1.8023`, `4L-Joint` `1.8139`) beat equal-byte `1L-Wide` (`1.8153`)**, while `greedy_freeze` (`1.8512`) and `simul_cascade` (`1.8580`) lagged; (3) **Zero diminishing returns on Fast-Weight Memory scaling**: `0H → 4H → 8H → 16H Hybrid-Delta` delivered `-0.0142 → -0.0169 → -0.0167` BPB per doubling (`-0.0478` BPB / `+1.84%` Top-1 total at `+6%` runtime and `0` weight bytes), beating both Hard-Delta (`1.7829`) and Hebbian (`1.7786`).

### FineWeb-Edu `50m → 250m → 1g` Wall #3 Scaling Sweep (`16 MB` & `64 MB`, [`logs/v30_overnight_fineweb_scaling.log`](logs/v30_overnight_fineweb_scaling.log))

| Budget | Model (`100%` Compositional `v30` vs. Controls) | `50m` (`13.1M`) Val-100K / 500K | `250m` (`64.0M`) Val-100K / 500K | `1g` (`254.2M`) Val-100K / 500K | Slope `α` (`500K`) | `Δ BPB` (`50m→1g`) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **`16 MB`** | `transformer_bf16` (`15.94 MB`) | `1.5342 / 1.5594` | `1.3957 / 1.4295` | **`1.2617 / 1.2949`** | `+0.0624` | `-0.2645` |
| **`16 MB`** | `deltanet_bf16` (`15.92 MB`) | `1.5777 / 1.6031` | `1.4803 / 1.5082` | `1.2836 / 1.3138` | **`+0.0663`** | **`-0.2893`** |
| **`16 MB`** | `tsetlin_v29_1` (95% n-gram, `15.99 MB`) | `1.7335 / 1.7600` | `1.8081 / 1.8403` | `1.7980 / 1.8296` | `-0.0134` | `+0.0696` |
| **`16 MB`** | **`tsetlin_v30` (`2L-Joint`, `15.36 MB`, 0 n-grams)** | `1.7731 / 1.8023` | `1.7583 / 1.7883` | `1.7675 / 1.7998` | **`+0.0006`** | `-0.0025` |
| **`64 MB`** | `transformer_bf16` (`63.65 MB`) | `1.4776 / 1.5033` | `1.3147 / 1.3486` | **`1.1482 / 1.1808`** | `+0.0810` | `-0.3225` |
| **`64 MB`** | `deltanet_bf16` (`63.17 MB`) | `1.5115 / 1.5403` | `1.3617 / 1.3897` | `1.1576 / 1.1909` | **`+0.0861`** | **`-0.3494`** |
| **`64 MB`** | `tsetlin_v29_1` (95% n-gram, `62.24 MB`) | `1.7028 / 1.7298` | `1.7184 / 1.7490` | `1.6143 / 1.6400` | `+0.0173` | `-0.0898` |
| **`64 MB`** | **`tsetlin_v30` (`2L-Joint`, `61.54 MB`, 0 n-grams)** | `1.7394 / 1.7699` | `1.7145 / 1.7467` | `1.7105 / 1.7451` | `+0.0048` | `-0.0248` |
| **`64 MB`** | **`tsetlin_v30_4L` (`4L-Joint`, `61.87 MB`, 0 n-grams)** | `1.7562 / 1.7856` | — | `1.7255 / 1.7550` | `+0.0058` | `-0.0306` |

- **Honest Overnight Verdict (Why `v31` Targets Sparse Ternary `{-1, 0, +1}` Latches)**:
  - **What worked**: At `16 MB`, `v30` eliminated `v29.1`'s pruning collapse (`α = -0.0134 → +0.0006`, beating `v29.1` `1.7998` vs `1.8296` at `1g`). At `64 MB`, `v30` beat `v20+v27` (`1.7105` vs `1.7182` Val-100K) with **zero n-gram clauses**, and `4L-Joint` scaled slightly steeper than `2L-Joint` (`α = +0.0058` vs `+0.0048`). Raw `15 × 80`-tok `1g 64 MB` rollouts (`Top-4`, zero floats, unfiltered) hit `QuoteBal = 100.0%` / `ParenBal = 93.3%` / `TopicRet = 46.7%/53.3%` (`2L-Joint`, tracking topics like `"federal government"` and `"global warming"`).
  - **What stalled**: `v30`'s scaling slope (`α = +0.0048`–`+0.0058`) remains **14×–18× flatter** than `transformer_bf16` (`+0.0810`) and `deltanet_bf16` (`+0.0861`), with `1g` (`1.7105`) barely below `250m` (`1.7145`) because dense active latches (`s ∈ [-7, +7]`) share and overwrite weights on every token (and unfiltered rollouts loop heavily: `GREEDY 4g-Loop = 87.8%`, `TOP4 = 40.3%`). Also `64 MB 2L-Joint` (`H=2560`) dropped to `33.5k tok/s` when `max_sb` fell from `64 → 32` (`4L-Joint H=1536` held `51.3k tok/s`).

## `v31` Sparse Ternary-Latch (`s ∈ {-1, 0, +1}`) Phase 1 CPU Ablation ([`logs/v31_wt2_cpu_phase1.log`](logs/v31_wt2_cpu_phase1.log))

To test whether `v30`'s flat scaling slope stems from dense activation interference (`87.5%` active `int4` latches overwriting shared weights on every token), `v31` adds per-latch `int16` deadband thresholds `T_thr[L, H]` with pure-integer minibatch homeostasis (`±1` toward `M >> density_shift`), keeping the `int8` storage and `__dp4a` GEMM kernels untouched. Bit-exact CPU↔GPU parity passes **`7/7` (`max_abs_diff = 0`)** on real `sm_120` hardware (`make test-v31`) across all 48 weight/optimizer tensors, `T_thr`, `stats_out`, multi-segment streaming eval, and `V30PureIntGenerator` (`0` FP instructions in C99 `.so`, `0` FP keywords in CUDA).

| Config (`WT2`, `400k` toks, 2 ep, `2L-Joint H=512 Hs2=128`, 0 n-grams) | Weights | Val-100K BPB (Cls + Wrd) | Top-1 | Active Dens. | Dead Latches | Mean `T` | CPU Decode |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v30` `int4 [-7,+7]` (control)** | `6.88 MB` | **`2.0012`** (`1.3354 + 0.6658`) | **`18.50%`** | `87.5%` | `0 / 1024` | — | `143.1 us/tok` |
| **`v31` `DB-STE 50.0%` (`s=1`)** | `6.89 MB` | **`2.0086`** (`1.3445 +` **`0.6641`**) | `18.32%` | `50.5%` | `0 / 1024` | `95.0` | `124.1 us/tok` (`1.15×`) |
| **`v31` `DB-STE 25.0%` (`s=2`)** | `6.89 MB` | `2.0470` (`1.3755 + 0.6715`) | `17.16%` | `26.4%` | `0 / 1024` | `171.8` | `97.2 us/tok` (`1.47×`) |
| `v31` `k-WTA 12.5%` (`s=3`, CPU-only, BZ) | `6.88 MB` | `2.0521` (`1.3713 + 0.6808`) | `16.95%` | `12.5%` | `0 / 1024` | — | `108.4 us/tok` (`1.32×`) |
| `v31` `DB-STE 12.5%` (`s=3`) | `6.89 MB` | `2.0988` (`1.3985 + 0.7003`) | `16.27%` | `13.2%` | `0 / 1024` | `180.0` | **`86.3 us/tok`** (`1.66×`) |
| `v31` `DB-BZ 25.0%` (`s=2`, initial ablation) | `6.89 MB` | `2.1141` (`1.4028 + 0.7113`) | `16.45%` | `35.3%` | `0 / 1024` | `224.7` | `105.3 us/tok` |
| `v31` `DB-BZ 12.5%` (`s=3`, initial ablation) | `6.89 MB` | `2.1536` (`1.4143 + 0.7393`) | `16.14%` | `18.9%` | `0 / 1024` | `201.8` | `86.8 us/tok` |

- **Key Phase 1 Diagnostic (`DB-BZ → DB-STE`)**: With the initial boundary-zone credit gate (`|mn| ∈ [T/2, 2T]`), `T_thr` climbed from `16` to `202–225` (near the `±256` `tanh` rail), blocking Int-eProp in the entire linear `[0, ~110]` region of `tanh`. Switching `ternary_mode = 1` to straight-through Int-eProp (`ud_raw` / `gd_raw`), keeping `W_u_rec`/`W_g_rec` shifts at `v30` defaults (`rec_shift_adj = 0`), starting from density-matched `t_init` (`128 / 192 / 216`, `t_max = 248`), and compensating readout shifts (`-3` for `s ∈ {1, 2}`, `-4` for `s >= 3`) recovered **`-0.0671` BPB** at `25%` (`2.1141 → 2.0470`) and brought **`DB-STE 50%`** within **`+0.0074` BPB** of `v30 int4` while beating it on Stage-2 Word BPB (`0.6641` vs `0.6658`) with `0` dead latches and tight native `T = 96` calibration (`nat96 = 2.0130` at `50%`, exact at `25%` and `12.5%`).

### `v31` Phase 2 FineWeb-Edu GPU Slope Gate (`50m → 250m`, `16 MB`, [`logs/v31_gate_fineweb_gpu.log`](logs/v31_gate_fineweb_gpu.log)) — **NO-GO**

| Config (`2L-Joint H=768 Hs2=480`, `15.36 MB`) | `50m` Val-100K / 500K | `250m` Val-100K / 500K | `Δ100K` / `Δ500K` | `Cls` `50m → 250m` | `Wrd` `50m → 250m` | Dens. / Dead | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v30` `int4 [-7,+7]` (ctrl)** | **`1.7731 / 1.8023`** | **`1.7583 / 1.7883`** | `-0.0148 / -0.0140` | `1.2599 → 1.2565` (`-0.0034`) | `0.5132 → 0.5018` (`-0.0114`) | `int4` / — | `CTRL` |
| `v31` `DB-STE 50.0%` (`s=1`) | `1.8266 / 1.8531` | `1.8067 / 1.8397` | `-0.0199 / -0.0134` | `1.2923 → 1.2899` (`-0.0024`) | `0.5343 → 0.5168` (`-0.0175`) | `50.7%` / `0` | **`NO-GO`** |
| `v31` `DB-STE 25.0%` (`s=2`) | `1.8651 / 1.8940` | `1.8569 / 1.8890` | `-0.0082 / -0.0050` | `1.3151 → 1.3145` (`-0.0006`) | `0.5500 → 0.5425` (`-0.0075`) | `28.6%` / `0` | **`NO-GO`** |

- **Decisive Falsification**: Homeostasis held exact target densities (`49.3%–50.7%` and `28.0%–28.6%`) with `0 / 1536` dead latches at `266k tok/s` (`0` overhead vs. `v30`), yet sparser latches moved **monotonically worse** on both baseline BPB and `50m → 250m` `Δ500K` (`-0.0140 → -0.0134 → -0.0050`). Crucially, **Stage-1 `Cls` BPB is effectively frozen across `5×` more data (`-0.0006` to `-0.0034` BPB)** at every density — ruling out dense activation interference and isolating **Stage-1 credit depth / representation learning** as the bottleneck (`v32`).

## `v32` Pure-Integer Direct Feedback Alignment (DFA) & Credit-Depth Falsification ([`logs/v32_dfa_wt2_cpu.log`](logs/v32_dfa_wt2_cpu.log)) — **NO-GO**

To test whether spatial credit depth explains `v30`'s frozen Stage-1 `Cls` BPB, `v32` adds pure-integer Direct Feedback Alignment (fixed random ternary/`int8` training-only `B_cls[L, H, 256]`, `0` inference bytes, `0` FP, `0` weight transport) across 4 modes (`1 = DFA-Replace`, `2 = DFA-Top` final-layer readout only, `3 = DFA-Add` hybrid `W_out^T e + B_cls e`, `4 = DFA-All`) in both C99 (`FP_COUNT = 0`) and CUDA (reusing byte-split `__dp4a` `sh_err_c_lo/hi`, **`5/5` `max_abs_diff = 0`** in the local fiber CUDA emulator via `make test-v32`, pending real-GPU confirmation).

We ran a zero-overfitting `5×` scaling check on **WikiText-2 pure Stage-1 `Cls` (`H=256, Hs2=0, 16H DeltaMem`, `0.4M (2e) → 2.0M (1e)`)**, matching the `50m → 250m` ratio, alongside a scratch-only **exact 1-step spatial integer backprop oracle** (`W_up^T @ du[l+1]`, `0` BPTT) and an `L1-Adam` weight-decay/step-size probe:

| Model (`WT2`, `H=256, Hs2=0, oc=4` unless noted) | `0.4M (2e)` `TrCls / VaCls` | `2.0M (1e)` `TrCls / VaCls` | `Δ VaCls` (`5×`) | `W_out` RMS (`2.0M`) |
| :--- | :---: | :---: | :---: | :---: |
| `v30 4L-Casc` (greedy `lm=1, oc=5`) | `1.4035 / 1.4037` | — | — | — |
| `v30 4L-Joint` (default `oc=5`) | `1.3527 / 1.3701` | — | — | — |
| `v30 1L-Joint` (`oc=4`) | `1.3426 / 1.3641` | `1.3291 / 1.3142` | `-0.0499` | `14.5` |
| `v30 2L-Joint` (`oc=4`) | **`1.3131 / 1.3496`** | `1.3011 / 1.2914` | `-0.0582` | `8.9` |
| **`v30 4L-Joint` (`oc=4`, control)** | `1.3329 / 1.3680` | `1.3017 /` **`1.2881`** | **`-0.0799`** | `9.5` |
| `v32 4L DFA-Replace` (`int8 s=8, oc=5`; `tern s=3`) | `1.3662 / 1.3823` (`1.3831`) | — | — | — |
| `v32 4L DFA-Add` (fixed `tern s=4, oc=4`) | `1.3159 / 1.3546` | `1.3118 / 1.3034` | `-0.0512` | `10.1` |
| `v32 4L DFA-Add` (annealed `s=4→5→6→off, oc=4`) | — *(see fixed)* | `1.3014 / 1.2933` | `-0.0613`* | `9.8` |
| `ORACLE 4L-Joint Spatial-BP` (`W_up^T`, `0` BPTT, scratch) | `1.3169 / 1.3518` | `1.3010 / 1.2925` | `-0.0593` | `7.2` |
| `v30 2L-Joint` (`wd=0, step=2×, bc=16`, probe) | — | **`1.2997`** `/ 1.3001` | — | `16.9` (`max=127`) |
| `v30 2L-Joint` (`wd=10, step=1×, bc=8`, probe) | — | `1.3026 / 1.2971` | — | `11.9` (`max=113`) |

- **Decisive Six-Way Falsification (`TrCls = 1.301` Floor)**:
  - **Early training (`0.4M`)**: `v32 4L DFA-Add` (`rsh=4`) beat `v30 4L-Joint` by **`-0.0134` `VaCls`** (`1.3546` vs `1.3680`, capturing `83%` of exact spatial backprop's `-0.0162` gain and beating it on `TrCls` `1.3159` vs `1.3169`) by breaking layer symmetry while `W_out_cls` is small.
  - **At `5×` scale (`2.0M`)**: Un-annealed `DFA-Add` fell behind (`1.3034` vs `1.2881`) because fixed `B_cls >> 4` stayed stronger than learned `W_out_cls >> 8`. Annealing `rsh = 4 → 5 → 6 → off` recovered `-0.0101` (`1.2933`), matching exact spatial backprop (`1.2925`). **Crucially, even exact `W_up^T @ du[l+1]` spatial backprop (`TrCls = 1.3010`) and removing `L1-Adam` weight decay + doubling `step_q6` (`TrCls = 1.2997`, `max = 127`) collided with `v30 2L/4L` (`1.3011 / 1.3017`) to three decimal places.** (Classic `DFA-Top` with no early-exit readouts also lagged on `200k` at `2.2886` vs `2.1428`, though with a residual skip `2.3062` still beat un-normalized `ORACLE 4L-Top Spatial-BP` `2.5686`.)
  - **Verdict**: **Spatial credit depth, dense activation interference (`v31`), and `L1-Adam` weight decay/step truncation are all ruled out** as the `1.301` floor (so we skip a full `v32` GPU sweep). Also note `v30 4L-Joint` **already** beats `2L-Joint` at `2.0M` (`1.2881` vs `1.2914`) once `out_cls_rsh` is kept at `4` instead of bumped to `5`.

### Parked Hypotheses (Recurrent Compositional Track, Saved Before `v33` Binary-Output Pivot)
Before revisiting the dense `v30–v32` recurrent track, `v33` pivots back to **native binary-output Tsetlin Machines** (true bitwise `A ∧ B` clauses + binary voting, testing 64-bit/128-bit verbose semantic ECOC + `XOR`/`POPCNT` vs. a 13-bit autoregressive semantic binary tree with exact calibrated BPB). If we later return to the `v30–v32` `TrCls = 1.301` ceiling, the remaining open hypotheses are:
- **Option A — Multiplicative Conjunctions & Per-Channel Gating**: Add pure-integer `SwiGLU`/bilinear latch gating (`(u * g_lat) >> 8`, 1 extra `__dp4a`, `0` FP, `0` BPTT) and/or per-channel forget gating to move beyond `v30`'s additive `tanh` on isolated `64×64` blocks and shared scalar zone `alpha[l][ts]`.
- **Option B — Learned-Key Memory + Temporal-Credit Reference**: Replace the `16H` frozen hash keys in `DeltaMem` with pure-integer learned-key content-addressed memory/attention, paired with a quick FP32 `GRU` (`0`-BPTT vs. truncated-BPTT) reference on the exact same `0.4M → 2.0M` WT2 split to quantify the `TrCls` gap vs. `1.301`.
- **Minor `v30–v32` Implementation Notes**: Keep `out_cls_rsh = 4` (not `5`) when benchmarking `4L-Joint` at `H=256`, and note that [`v28_l1adam_step_i16`](v28_scaling/v28_integer_math.h#L117) still uses uncoupled `wd_shift = 10` (harmless at `2.0M`, but can cause slight late-epoch drift over very long `1g` runs).

## `v33` Native Binary-Output Tsetlin LM: ECOC vs. Semantic Binary Tree ([`logs/v33_binary_tsetlin_wt2_cpu.log`](logs/v33_binary_tsetlin_wt2_cpu.log))

To return from `v30–v32`'s dense `int8` RNN back to native bitwise `A ∧ B` Tsetlin conjunctions and `0/1` voting, `v33` adds a **6-bit bit-sliced SWAR Tsetlin Automaton kernel** ([`tsetlin_v33_binary_kernel.c`](tsetlin_v33_binary_kernel.c), 64 literals/`uint64_t`, plane 5 stored contiguously as the 1-bit `inc` inference mask, exact branchless Type Ia/Ib/II, **`0` FP instructions**, **`0` `float`/`double` keywords**, `gcc -O3 -march=native -Wall -Wextra -Werror`) and compares parallel verbose ECOC (`XOR`/`POPCNT`) vs. an autoregressive semantic binary tree (`O(log V)` greedy decode) vs. an Anchored-Clause Binary Tree (`v33-ABT`) on the exact WikiText-2 `BPE-8192` `Val-100KB` split (`25,442` scored tokens incl. post-reset bias tokens; `400k` unigram = `2.6358` BPB / `4.10%` T1; `v30-2L-Joint` `400k` ref = `2.0012` BPB / `18.50%` T1 / `143.1 µs/tok`). *(Floats are used only offline for train-only PPMI-SVD codebook construction and final BPB evaluation.)*

| Track / Model (`WT2 Val-100KB`, `0` FP, `0` BP) | Scale | Size | `Val BPB` (`nat64`) | `Top-1` | `µs/tok` | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `TRAP Naive-13` (ECOC, `no copy`) | `400k (2e)` | `0.28 MB` | `2.624` *(s+u)* | `5.2%` *(raw)* | `26.9 / 60.1` | Only `-0.012` vs unigram |
| `CTRL Random-64` (ECOC, `no copy`) | `400k (2e)` | `0.33 MB` | `2.581` *(s+u)* | `7.2%` *(raw)* | `20.7 / 48.8` | `54.61%` bit acc |
| `SimHash-64` (ECOC, `no copy`) | `400k (2e)` | `0.33 MB` | `2.475` *(s+u)* | `5.8%` *(raw)* | `14.6 / 34.4` | Multimodal collision drops raw T1 |
| `ECOC-64 SimHash` (`+copy, C=2048`) | `400k (2e)` | **`0.54 MB`** | `2.340` *(s+u)* | `14.7%` *(raw)* | `30.7 / 52.8` | `62.72%` bit acc; beats `PCA` (`2.374`) |
| `ECOC-128 SimHash` (`+copy, C=2048, L<=2`) | `400k (2e)` | `0.72 MB` | `2.371` *(h+u)*\* | **`15.3% / 17.7%`** | `57.8 / 72.1` | Raw `POPCNT` / `s+u` Top-1 |
| `BS-CTM Naive-13` (`C=768, L~4.8`) | `400k (2e)` | `6.22 MB` | `2.4138` (`2.5068`) | `13.81%` | `15.0` | `f = 12.0` (`1.6%` fire) |
| `BS-CTM Sem-Bal-13` (`C=768, L~4.9`) | `400k (2e)` | `6.22 MB` | `2.3341` (`2.3401`) | `13.26%` | `15.2` | Beats `Granmo T=64` (`2.3465`, `nat64=2.5453`) |
| `BS-CTM Huffman` (`C=768, L~5.0`) | `400k (2e)` | `6.22 MB` | `2.3296` (`2.3296`) | `12.90%` | `11.5` | `9.9` avg bits/tok |
| `BS-CTM Sem-Freq` (`C=768, L~4.9`) | `400k (2e)` | `6.22 MB` | `2.2878` (`2.2878`) | `13.89%` | `11.5` | `f = 11.5` (`1.5%` fire) |
| **`BS-CTM Sem-Freq L<=2 TA`** (`sw=96`) | `400k (2e)` | `6.22 MB` | **`2.1661`** (`2.1661`) | `15.21%` | `25.6` | `f = 153.7` (`20%`); beats `FRZ L=2` (`2.1904`) |
| **`ABT Sem-Freq 8MB`** (`+copy, wr=1`) | `400k (3e)` | `8.12 MB` | **`2.1108`** (`2.1108`) | `18.03%` | **`1.0–1.1`** | `~130–143×` faster than `v30` (`4.5–5.0s` tr) |
| `Byte Sem-Freq` (`C=1024`, 0 tokenizer) | `1.61M B` | `0.40 MB` | `3.5004` (`3.5004`) | `34.89%` | `5.0 / B` | Beats raw `ASCII-8` (`3.6476`) |
| `Byte ABT Sem-Freq 4MB` (`2ep`) | `1.61M B` | `4.00 MB` | `2.5255` (`2.5255`) | `49.43%` | `0.5 / B` | 4-byte window = ~1 word |
| **`BS-CTM Sem-Freq L<=2 TA`** (`sw=48`) | `2.0M (1e)` | `6.22 MB` | **`2.0837`** (`2.0837`) | `14.52%` | `14.0` | `-0.0906` vs `0.4M` (`2.1743`); beats `FRZ L=1` (`2.0941`) |
| **`ABT Sem-Freq 4MB`** (`+copy, wr=2`) | `2.0M (2e)` | `4.12 MB` | **`1.9887`** (`2.0037`) | `18.31%` | **`0.8`** | Beats `2.7M MKN-4 <=4MB` (`2.087`) at `~666×` speed |
| **`ABT Sem-Freq 8MB`** (`+copy, wr=2`) | `2.0M (2e)` | `8.12 MB` | **`1.9583`** (`1.9835`) | `18.93%` | **`1.4`** | `~30×` faster than `v20 <=8MB` (`1.708`, `42.0 µs`) |
| **`ABT Sem-Freq 16MB`** (`+copy, wr=2`) | `2.0M (2e)` | `16.12 MB` | **`1.9423`** (`1.9729`) | **`19.44%`** | **`1.7`** | `17.8s` train on 1 CPU core |

*\*`ECOC-128`'s logged `s+u` (`2.751`) was under-calibrated because the trimmed tau scan stopped at `512` before scaling `tau` by `M` (fixed afterward in [`tsetlin_lm_v33_binary.py`](tsetlin_lm_v33_binary.py)).*

- **Key Findings**:
  - **Semantic-Frequency Tree wins over ECOC**: `Sem-Freq` gives exact calibrated chain-rule BPB (`nat64 == bpb_cal`), zero multimodal collisions, and `0.8–14 µs/tok` `O(log V)` decode, whereas parallel ECOC suffers multimodal centroid collisions (`5.8%` raw T1 without copy) and requires an `8,192`-way `POPCNT`/softmax scan for decoding.
  - **Clause-density fix & genuine TA learning**: Initial `L_max = 6` clauses over-specialized to `L = 4.91` (`f = 1.5%` firing). Capping `L_max = 2` (`f = 20%`) recovered **`-0.1217` BPB** (`2.2878 → 2.1661`), beat frozen random `L = 2` (`2.1904`, `-0.0243` Val / `-0.0559` Tr), and at `2.0M` **flipped ahead of `FROZEN L = 1`** (`2.0837` vs `2.0941`, `-0.0104` Val / `-0.0335` Tr).
  - **Pool dilution vs. copy gate**: At `2.0M` (`no copy`), adding 256 raw `+state` bits into the same shared `C = 768` pool slightly diluted local `t-1..t-4` capacity (`2.2439 → 2.2593`), while the direct node-aligned POPCNT `+copy` gate delivered **`-0.1756` BPB** on `BS-CTM` and **`-0.1249` BPB** on `ABT 8MB wr=1`. Coarse `Sem-Bal-13` `d0-7 = 1.4197` (`2.0M`) sits `+0.1316` behind `v30/v32`'s dense `VaCls = 1.2881` at `~10×` faster decode.

### `v33.1` Pure Dynamic `BS-CTM`: Pool Split, Depth-Banding & Stacked `L1 → L2` ([`logs/v33_1_stacked_tsetlin_wt2_cpu.log`](logs/v33_1_stacked_tsetlin_wt2_cpu.log))

Keeping zero n-grams, zero anchored hashes, zero floats, and zero backprop, [`tsetlin_v33_1_stacked_kernel.c`](tsetlin_v33_1_stacked_kernel.c) (`GCC_OK`, **`0` FP instructions**, **`0` `float`/`double` keywords**) adds per-clause `[w_lo, w_hi)` pool masking over symmetric pos+neg context (`NW = 23`), depth-banded `d0–7` (`<= 255` nodes) vs. `d8+` (`~7,936` nodes) readout/credit routing, 2-layer stacked `L1 → L2` (`h1` bitmasks), 2-word `(first_w, last_w)` early exit, and unbiased stochastic rounding. [`tsetlin_lm_v33_1_stacked.py`](tsetlin_lm_v33_1_stacked.py) also adds a `v15_algn` binary tree whose `d0–7` matches `v30/v32`'s exact 256-class Stage-1 target (`bias-only BPB = 2.6358 == 2.6358`).

| Model (`WT2 Val-100KB`, `0` n-grams, `0` hashes) | Scale | Size | `Tr / Val BPB` (`nat64`) | `Top-1` | `µs/tok` | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `v33 FLAT C=768 L<=2` (`SemFreq`) | `400k (2e)` | `6.22 MB` | `1.9318 / 2.1661` (`2.1661`) | `15.21%` | `25.6` | Prior `v33` baseline |
| `FLAT C=768` (`256 t12+256 loc+128 st+128 m`) | `400k (2e)` | `6.25 MB` | `1.9110 / 2.0994` (`2.0994`) | `16.87%` | **`8.5`** | Beats `v33-ABT 16MB` (`2.1040`) |
| `BAND 4096/512` (`SemFreq`, 3-way) | `400k (2e)` | `5.77 MB` | `1.8855 / 2.0693` (`2.0693`) | `18.25%` | `42.9` | `-0.0398` vs flat `2.1091` |
| **`B5 4096/512`** (`SemFreq`, `wr=4/2, sw=24/48`) | `400k (2e)` | **`5.77 MB`** | `1.8350 /` **`2.0380`** (`2.0380`) | **`18.48%`** | **`35.0`** | `+0.0368` vs `v30` (`2.0012`); `4.1×` faster |
| `B5 JNT 2k→2k/512` (`SemFreq`, stacked) | `400k (2e)` | `5.91 MB` | `1.8448 / 2.0461` (`2.0461`) | `18.37%` | `62.4` | `+0.0081` behind flat `B5 4096/512` |
| `B5 4096/512` (`v15Algn`, `wr=4/2`) | `400k (2e)` | `5.80 MB` | `1.8536 / 2.0595` (`2.0595`) | `18.34%` | `35.3` | `d07=1.3812 + d8p=0.6784` |
| `B5 4096/512` (`SemFreq`, `1ep`) | `2.0M (1e)` | `5.77 MB` | `1.8835 / 1.9420` (`1.9420`) | `17.39%` | `46.3` | Edges `v33-ABT 16MB` (`1.9423`) |
| **`B5 4096/512`** (`SemFreq`, `2ep` settle) | `2.0M (2e)` | **`5.77 MB`** | `1.8296 /` **`1.9085`** (`1.9085`) | `17.40%` | **`37.3`** | Beats `2.7M MKN-4 <=8MB` (`1.927`) at `12.5×` speed |
| `B5 4096/512` (`v15Algn`, `1ep`) | `2.0M (1e)` | `5.80 MB` | `1.9116 / 1.9777` (`1.9777`) | `18.91%` | `39.4` | `d07=1.3461 + d8p=0.6316` |
| `v15 B5 FLAT 4096` (coarse `d0–7` only) | `2.0M (2e)` | `1.73 MB` | `Tr07=1.3106 / Va07=1.3324` | — | `31.4` | `+0.0443` vs `v30/v32` `VaCls=1.2881` |

- **Key Findings**:
  - **Pool split & depth-banding drove the entire leap**: Splitting `st [12,19)` alone did not beat `loc`-only (`2.2961` vs `2.2760` `no-cp`), whereas dedicating separate pools to symmetric `mem [19,23)` and sharp `t1/t12 [0,4)/[0,8)` cut `no-cp` from `2.2954 → 2.2246` (`-0.0708`). Reallocating the readout from flat `C = 768` (`96.9%` spent on `d8+`) to `C0 = 4096 / C1 = 512` (`5.77 MB`, or `~4.98 MB` if `L <= 2` masks are packed as `uint16[2]`) delivered **`-0.1295` BPB** across `5×` data (`2.0380 → 1.9085`, `d07: 1.4341 → 1.3535`, `d8p: 0.6039 → 0.5550`), beating `v33` `BS-CTM` (`2.0837`) by **`-0.1752` BPB**.
  - **2-layer stacked `L1 → L2` — healthy, but `NO-GO` vs. flat `L <= 2`**: Stacking eliminated firing starvation (`f = 104+138` to `336+160`, `92%–99%` unique `L2` clauses, ~45% cross-pool `loc ∧ st`), beat frozen `L1+L2` (`-0.0287` `v15` / `-0.0320` `SB13`), and `JNT` beat `SEQ` (`-0.0128` / `-0.0136`), while `td=1` top-down credit trailed `td=0` (`1.4692` vs `1.4513`). Yet at equal matched width/`wr`, flat `L <= 2` won every head-to-head (`v15` `400k`: `FLAT 4096` **`1.3792`** vs `JNT 2k→2k` `1.3889`; `2.0M`: **`1.3462`** vs `1.3525`; `SB13` `2.0M`: `FLAT 4096` `1.2668`). A scratch-only **De Morgan non-monotone `L2` (`h1[a] ∧ ~h1[b]`, `/tmp/libtsetlin_v33_1_dm.so`, `DM_FP = 0`)** raised `L2` firing to `358–491` (`98.3%–99.5%` unique) yet still tied `AND`-of-`AND` (`1.3903` `DM-MIX`, `1.3910` `DM-ALL`), showing raw pairwise `L2` over `2,048` sparse `L1` bits (`~2.1M` pairs) needs a learned pooling bottleneck rather than raw `AND`s. *(Parked edge track: `v33` Option 1 `ABT + 4-head POPCNT`.)*

### `v33.2` Sparse 3-Tier 4-Head `BS-CTM` ([`logs/v33_2_sparse_tsetlin_wt2_cpu.log`](logs/v33_2_sparse_tsetlin_wt2_cpu.log))

Keeping zero n-grams, zero anchored hashes, zero floats, and zero backprop, [`tsetlin_v33_2_kernel.c`](tsetlin_v33_2_kernel.c) (`V332_GCC_OK`, **`0` FP instructions**, **`0` `float`/`double` keywords**) + [`tsetlin_lm_v33_2.py`](tsetlin_lm_v33_2.py) pair three pure-integer upgrades after first falsifying the threshold-pooled `L1 → L2` bottleneck:

1. **Step 1 — Option B (Threshold-Pooled `L1 → L2`) `NO-GO` / Dropped**: Tested on `v15_algn` `d0–7` (`N0 = 255`, BFS-ordered) across Modes 1–4 (Top-Node `z_t`, DFA `B_dfa ∈ {-1,0,+1}`, 1-hop `W_lat^T`, and recurrent `z_{t-1}`; `P = 64/128`, `L2 <= 2/3`, joint & sequential). All runs stayed balanced and unstarved (`zm = 0.50–0.55`, `u2 = 1566–2029/2048`), yet every equal-byte config lost monotonically to `CTRL B5 FLAT 4096` (`1.3805` at `400k`; `v33.1` ref `1.3792`): `3k→1k` `1.3866`, `2k→2k` `1.3917` (best equal-byte, `M1 TopNode P64 L2<=3 JNT`), `1k→3k` `1.4055`, `P128` `1.3918`, `M4 +z_{t-1}` `1.3946`, `M2 DFA` `1.3954`, `M3 Wlat^T` `1.3997`/`1.4101`, `SEQ` `1.4301`. Even an additive `+50%`-byte `4k→2k` (`1.52 MB`) only moved `1.3786` (`-0.0019`), and at `2.0M` `M1 P64 2k→2k L2<=3 JNT` widened its loss to **`1.3754` (`1e`) / `1.3559` (`2e`)** vs. `B5 FLAT 4096` (`1.3462` / `1.3324`, `+0.0235`). The scratch probe kernel was kept out of the repo.
2. **`uint16[2]` Sparse Clause Packing (`4 B/clause` vs. `184 B/clause`)**: Branchless 4×-unrolled L1d-resident eval using sentinel `1472` (`xb[1472] = 0`) for empty clauses and `lit1 = lit0` for 1-literal clauses (a transient 64-clause `ctzll` variant was `+0.9–1.4 µs` slower and reverted). Verified **100% bit-exact** (`logit_max_abs_diff = 0`, `pred_diffs = 0`) vs. dense bitmasks: `SF 2t_4k_512 leg1H` drops `5.77 MB (43.9 µs)` → **`4.97 MB (10.9 µs)`** (**`4.04×` faster**, `-0.80 MB`); `SF 3t_8ks_4k_512 4H` (`2.0M`) drops `6.57 MB (87.5 µs)` → **`5.05 MB (19.7 µs)`** (**`4.44×` faster**, `-1.52 MB`).
3. **3-Tier Depth Banding + `v20`-Style 4-Head `POPCNT` Induction**: Supports 3-tier `d0–3` / `d4–7` / `d8+` (`15 / 231 / 7,945` nodes on `SemFreq`) with optional shared-prefix clause reuse (`b5_pool_nested`), plus strictly causal `H0u`/`H0b` (top-4 exact `t-1` and `t-2,t-1`), `H1` (top-4 `t-2` skip-gram), `H2` (top-4 fuzzy `POPCNT` with decoupled `h2_win` so `H0/H1` scan `uint16` IDs without `ring_c64` misses), and `H3` (`O(1)` bounded sliding-window Bayesian Dirichlet-excess subtree cache via pure-integer `ln_q4`, fixing unbounded-doc cross-article drift since WT2 prep emits `tr_rst.sum() = 0` / `va_rst.sum() = 0`).

| Model (`WT2 Val-100KB`, `v33.2` = `4H`, `H3 w=2048 sc=64`, `0` n-grams, `0` hashes) | Scale | Size | `Val BPB` (`1e` / `2e`, `nat64 == cal`) | `d07 + d8p` (`2e`) | `Top-1` (`2e`) | `µs/tok` (incl. `push`) | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `v33.1 B5 4096/512` (`SemFreq`, ref) | `400k (2e)` | `5.77 MB` | `— / 2.0380` | `1.4341+0.6039` | `18.48%` | `35.0` *(excl. push)* | Prior `v33.1` best (`W=256`, dense) |
| **`v33.2 SF 2t_4k_512`** `W256/256` | `400k (2e)` | **`4.98 MB`** | `— /` **`1.9679`** | `1.4170+0.5510` | `18.68%` | **`12.7`** | `-0.0701` vs `v33.1` at matched `W=256` |
| **`v33.2 SF 2t_4k_512`** `W1024/128` | `400k (2e)` | **`4.98 MB`** | `— /` **`1.9275`** | `1.3874+0.5402` | `20.25%` | `16.0` *(13.6 sum)* | Matches `2.7M MKN-4 <=8MB` (`1.927`) on `6.7×` less data |
| `v33.2 SF 3t_8ks_4k_512` `W1024/128` | `400k (2e)` | `5.05 MB` | `— /` **`1.9231`** | `1.3829+0.5403` | `20.66%` | `19.7` | Bit-exact (`diff=0`), `4.31×` vs dense `85.1 µs` |
| `v33.2 SF 3t_8ks_4k_512` `W2048/128` | `400k (2e)` | `5.05 MB` | `— /` **`1.9102`** | `1.3743+0.5359` | **`21.20%`** | `21.6` | `-0.1278` vs `v33.1`; `43.2s` train |
| `v33.2 v15_algn 2t_4k_512` `W1024/128` | `400k (2e)` | `5.01 MB` | `— / 1.9496` | `1.3353+0.6143` | `20.66%` | `16.2` *(ctzll)* | Matches `v30` `Cls=1.3354` (see window note) |
| `v33.1 B5 4096/512` (`SemFreq`, ref) | `2.0M` | `5.77 MB` | `1.9420 / 1.9085` | `1.3535+0.5550` | `17.40%` | `37.3` *(excl. push)* | Prior `v33.1` best (`W=256`, dense) |
| **`v33.2 SF 2t_4k_512`** `W256/256` | `2.0M` | **`4.98 MB`** | `1.8663 /` **`1.8393`** | `1.3326+0.5067` | `18.07%` | **`12.4`** | Bit-exact (`diff=0`), `3.76×` vs dense `46.6 µs` |
| **`v33.2 SF 2t_4k_512`** `W1024/128` | `2.0M` | **`4.98 MB`** | `1.8324 /` **`1.8072`** | `1.3068+0.5004` | `19.97%` | **`13.9`** | `71.9k tok/s` single-core CPU (`134.4s` train) |
| `v33.2 SF 2t_4k_512` `W2048/128` | `2.0M` | **`4.98 MB`** | `1.8213 /` **`1.7964`** | `1.2998+0.4966` | `20.40%` | `16.1` | Breaks `1.80` BPB at `2.0M` (`144.9s` train) |
| `v33.2 SF 3t_6ks_3k_512` `W1024/128` | `2.0M` | **`4.79 MB`** | `1.8291 /` **`1.8042`** | `1.3064+0.4979` | `20.11%` | `16.7` | Best 3-tier accuracy/size at `W1024/128` |
| `v33.2 SF 3t_8ks_4k_512` `W1024/128` | `2.0M` | `5.05 MB` | `1.8309 /` **`1.8051`** | `1.3039+0.5013` | `20.10%` | `19.7` | Bit-exact (`diff=0`), `4.44×` vs dense `87.5 µs` |
| `v33.2 v15_algn 3t_8ks_4k_512` `W1024/128` | `2.0M` | `5.08 MB` | `1.8703 / 1.8405` | `1.2892+0.5513` | **`21.50%`** | `19.4` | `d07`: `1.3028` (`1e`) / `1.2892` (`2e`) vs `v30` `1.2881` |
| `v33.2 SF 2t_4k_512` `W1024/128` | `2.7M` | `5.01 MB` | `1.8433 / 1.8087` | `1.2947+0.5140` | `20.49%` | **`13.7`** | `SemFreq` rebuild shifts `+0.03 MB` (`8,126` seen) |
| `v33.2 SF 3t_6ks_3k_512` `W2048/128` | `2.7M` | **`4.81 MB`** | `1.8290 /` **`1.7939`** | `1.2849+0.5091` | `21.34%` | `18.0` | `-0.1331` vs `MKN-4 <=8MB` (`1.927`) at `25.9×` speed |
| **`v33.2 SF 3t_8ks_4k_512`** `W2048/128` | `2.7M` | `5.08 MB` | `1.8240 /` **`1.7897`** | `1.2809+0.5087` | **`21.45%`** | `21.6` | `-0.1373` vs `MKN-4 <=8MB`; `+0.0177` vs unpruned (`1.772`) |

*Accounting & fairness notes:* Static footprints match `v33.1` (`W_8 + b16 + uint16[2]` masks `+ child_l/r + tok_c64 +` head gates) plus `+8 KB` for `node_p1_q8` when `H3` is enabled; `H3`'s volatile scratch counters/ring use ~40 KB of runtime RAM. `W1024`/`W2048` + `H3(w=2048)` use a wider causal context than `v33.1` (`W=256`) and `v30/v32` (recurrent state + delta memory without an explicit token ring/cache); strict `W=256` rows are reported alongside above. At `400k`, `4H` + `H3(w=2048)` head ablation climbs smoothly from `noH` `2.1635` → `leg1H` `2.0410` → `H0` `2.0181` → `H0+H1` `2.0163` → `H0+H1+H2` `2.0132` → `4H+H3(w=1024)` `1.9654`, while 3-tier shared-prefix banding adds a further `-0.002` to `-0.004` BPB.

## `v33.3` OpenMP Scaling Gate & Live Rollout Audit ([`logs/v33_3_fineweb_gate_cpu.log`](logs/v33_3_fineweb_gate_cpu.log), [`logs/v33_3_wt2_rollouts.log`](logs/v33_3_wt2_rollouts.log), [`logs/v33_3_omp_verify.log`](logs/v33_3_omp_verify.log))

Deterministic, race-free wave-synchronous OpenMP C99 kernel ([`tsetlin_v33_3_kernel.c`](tsetlin_v33_3_kernel.c), **`0` FP instructions**, **`0` `float`/`double` keywords**, `-Wall -Wextra -Werror`) with adaptive hit-scaled delta merge (`merge_mode=2`, auto `sw_mult=2.0`, auto `sync_chunk=8192` for `T>=12`), bit-exact `T=1` parity vs. `v33.2` (`diff=0`), deterministic `T=2/4` (`diff=0`), and pure-integer `generate_batch` (greedy walk, exact ancestral, beam-16 Top-`k` + optional `nr=4`):

- **WT2 `2.7M` 15 × 80 Rollout Audit (`5.08 MB`, `1.7897` BPB, `T1=21.45%`)**: Raw `GREEDY` `4g-Loop=86.1%` (`21.6 µs/tok`), `TOP4` `45.7%` (`76.8 µs/tok`), `ANCESTRAL` `0.0%` (`17.7 µs/tok`), `GREEDY_NR4`/`TOP4_NR4` `0.0%` (`86.8/88.4 µs/tok`). Strong deep induction gates (`H3=108`, `H0u=97`, `H0b=87` at `d>=12`) drive copy-loop attractors without `nr=4`.
- **FineWeb-Edu `16 MB` Gate (`50m → 250m`, `3t_6ks_3k_1920`, `T=16` CPU, `0` n-grams / `0` FP / `0` BP)**:
  - `tsetlin_v33_3_w256` (`15.46 MB`, strict `W=256`, `H3` off): `1.9091 / 1.9399 → 1.8818 / 1.9136` (`Δ100K = −0.0273`, `α = +0.0086`, **`12.8 µs/tok`**, **`331.7k tok/s`** @ 250m) — `NO-GO (bpb=0 slp=0 spd=1)`.
  - `tsetlin_v33_3_w2048` (`15.47 MB`, `W=2048/128 + H3`): `1.8588 / 1.8903 → 1.8300 / 1.8627` (`Δ100K = −0.0288`, `α = +0.0093`, **`14.0 µs/tok`**, **`313.8k tok/s`** @ 250m) — `NO-GO (bpb=0 slp=0 spd=1)`. Nearly `2×` steeper than `v30` (`α = +0.0049`) and `7.2×` faster single-core decode (`14.0` vs. `100.2 µs/tok`), with `70%` of the gain in `d8+` (`0.4910 → 0.4709`) while `d0–7` barely moved (`1.3678 → 1.3591`).

## `v34` Credit Compass & `minGRU-4L` `16 MB` FineWeb-Edu Scaling Gate ([`logs/v34_credit_compass_wt2.log`](logs/v34_credit_compass_wt2.log), [`logs/v34_mingru_gate_gpu.log`](logs/v34_mingru_gate_gpu.log))

1. **WT2 Stage-1 `Cls` FP32 Credit Compass ([`v34_credit_compass.py`](v34_credit_compass.py), `H=256`, `V_c=256`, `0.4M (2e) → 2.0M (1e)`, `0` `DeltaMem`)**: Verified exact forward-only diagonal RTRL parity (`7.15e-07` vs. `T-BPTT`). Both temporal credit (`−0.018` to `−0.062`) and cross-channel state mixing (`~−0.037–0.040`) are required. Stacking `minGRU` with **strictly within-layer forward-only RTRL + joint readout + LayerNorm (zero cross-layer BPTT)** closed 100% of the gap: `mingru_2l_local_rtrl` (`1.2884`) beat `mingru_2l_tbptt` (`1.2937`) and tied `gru_1l_tbptt` (`1.2878`), while `mingru_4l_local_rtrl` (`1.2845`) beat `v30 4L-Joint + 16H DeltaMem` (`1.2881`). Restricting `TokEmb` to **1-step local gradients** (`local_rtrl_1semb`, strictly `O(H²)` per-layer trace, zero `O(V·H)` trace) retained `82–86%` of the gain (`1.2996` 2L / `1.2944` 4L vs. `1.3502` 2L `0-BPTT`).
2. **FineWeb-Edu `16 MB` GPU Gate ([`v28_scaling/v34_mingru_gate.py`](v28_scaling/v34_mingru_gate.py), native CUDA scan [`v28_scaling/v34_scan_cuda.cu`](v28_scaling/v34_scan_cuda.cu), `H=864`, `L=4`, tied `TokEmb`, `V=8,192`, `seq_len=512`, `16,384` tok/step, `50m (3e) → 250m (1e)`)**:

| Model | Params | Size | `50m` `100K / 500K` | `250m` `100K / 500K` | `d100K` | `d500K` | `alpha` | `T1 (250m)` | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `v33.3 w2048` (`int8`) | `16M*` | `15.47 MB` | `1.8588 / 1.8903` | `1.8300 / 1.8627` | `-0.0288` | `-0.0276` | `+0.0093` | — | `14.0 µs/tok` CPU |
| `v30 2L-Joint` (`int8`) | `~16M` | `15.36 MB` | `1.7731 / 1.8023` | `1.7583 / 1.7883` | `-0.0148` | `-0.0140` | `+0.0049` | — | `100.2 µs/tok` |
| `deltanet_bf16` | `8.35M` | `15.92 MB` | `1.5777 / 1.6031` | `1.4803 / 1.5082` | `-0.0974` | `-0.0949` | `+0.0384` | — | `T-BPTT` control |
| `transformer_bf16` | `8.36M` | `15.94 MB` | `1.5342 / 1.5594` | `1.3957 / 1.4295` | `-0.1385` | `-0.1299` | `+0.0548` | — | baseline |
| `v34_mingru4_fp32` | `16.05M` | `15.40 MB` | `1.6317 / 1.6638` | `1.5557 / 1.5898` | `-0.0760` | `-0.0740` | `+0.0286` | `24.09%` | `local-RTRL 1sEmb` FP32/TF32 |
| **`v34_mingru4_q8s8`** | **`16.05M`** | **`15.40 MB`** | `1.6295 / 1.6644` | **`1.5537 / 1.5907`** | **`-0.0758`** | **`-0.0737`** | **`+0.0285`** | `23.75%` | `w8+q8r+s8`; `NO-GO (v30=1 slp=0)` |
| `v34_mingru4_q8s4` | `16.05M` | `15.40 MB` | `1.6513 / 1.6867` | `1.5841 / 1.6194` | `-0.0672` | `-0.0673` | `+0.0256` | `23.21%` | `w8+q8r+s4`; `+0.0304` vs `q8s8` |
| `v34_mingru4_tbptt` | `16.05M` | `15.40 MB` | `1.5719 / 1.6059` | `1.4782 / 1.5157` | `-0.0937` | `-0.0902` | `+0.0364` | `26.42%` | `T-BPTT` control (`v30=1 slp=1`) |

- **Takeaways & fairness**: `v34_mingru4_q8s8` (`int8` weights + `Q8` gate/candidate/recurrence + `int8` state) suffered **zero quantization loss** vs. `fp32` (`1.5537` vs. `1.5557` `Val-100K`, `1.5907` vs. `1.5898` `Val-500K`), beat `v30` by **`−0.2046` BPB** and `v33.3 w2048` by **`−0.2763` BPB**, and achieved **`5.8×` steeper scaling** than `v30` (`α = +0.0285` vs. `+0.0049`) — landing `0.0042` shy of the pre-registered `−0.080` `d100K` bar while capturing `80.9%` of `v34_mingru4_tbptt`'s drop (`−0.0758 / −0.0937`). `int4` inter-layer state (`q8s4`) lost `+0.0304` BPB (`1.5841`), confirming `int8` state (`q8s8`) as the clean precision floor. *(Byte-budget note: `v34` arms share `H=864` / `16.05M` params = `15.40 MB` INT8 incl. FP32 scales/biases/norms, matching `v30`/`v33.3` `1 B/param` billing and `1.92×` the parameter count of `deltanet_bf16`/`transformer_bf16` `2 B/param`.)*

## Standalone Embedded C99 SRAM Engine ([`embedded_c99/`](embedded_c99/))

Zero-float, zero-`malloc`, zero-dependency C99/C++17 port of **`v12` Native Compact (`1.333` Val-12KB BPB / `41.2%` Top-1)** ready to flash directly onto **ESP32-S3** (internal SRAM `DRAM_ATTR` or Flash DROM `const`) or run natively on Linux/macOS (verbatim audit in [`logs/v12_embedded_c99_verify.log`](logs/v12_embedded_c99_verify.log)):

- **Exact Static Footprint**: **`255,148 B` (`249.17 KB`)** total static `const` model (`182.82 KB` aligned parallel sparse `W` + `52.89 KB` 256-bucket radix/key/row index + `5.69 KB` BPE-512 encoder/decoder + `5.64 KB` sparse `W_state` + `2.13 KB` POS/latches/bias) + **`10.21 KB`** `.text` code (`0 B` `.data`/`.bss`).
- **Mutable Runtime RAM**: **`2,972 B` (`2.90 KB`)** total (`924 B` persistent context incl. `16 B` unsupervised discourse latches & `128`-token ring buffer + `2,048 B` stack scratch).
- **Hard Audits**: **`0 / 4,042`** BPE-512 mismatches (`100.000%` bit-exact), **`0 / 2,066,432`** `Val-12KB` `int32` logit mismatches (`max_abs_diff = 0`), **`0`** floating-point instructions and **`0`** heap symbols (`-mno-sse -mno-sse2 -mno-mmx -msoft-float`), clean under `gcc -std=c99 -Werror`, `clang -std=c99 -Werror`, and `g++ -std=c++17 -Werror`.
- **Bare-CPU Decode**: **`2.10 µs/tok` (`477,244 tok/s` / `1,294.9 KB/s`)** on 1 core (`122×` faster than Python `v12`, `1,498×–2,532×` faster than matched FP32/Ternary Gated-DeltaNet). See [`embedded_c99/README.md`](embedded_c99/README.md) and [`embedded_c99/esp32s3_benchmark/`](embedded_c99/esp32s3_benchmark/) for 1-command PlatformIO / Arduino IDE ESP32-S3 flashing.

## Highlight Output (v12 — 100% Unsupervised 16B Latches + Native Compact `251.6 KB`, `1.333` BPB @ 251KB / `1.296` Full)

```text
v12 [COMPACT251] Exact Matched Split -> BPE-512 (2.97 B/tok) | Train: 606,002B (213,122 toks) | Val: 12,000B (4,036 toks) | Clauses: 9,660 | State: 16b (16B SRAM, ZERO word lists)
Auto-Discovered Parity Token: '"' (even_stories=99%, L1_div=2910)
Top Auto-Discovered Long-Range Latches:
  LATCH[ 0 ~'"'       ] (26 triggers): ['"', '!', ' can', '?', ' have', "'t", ' your', ' my', ' this', ' is']
  LATCH[ 1 ~' they'   ] (20 triggers): [' they', ' were', ' friends', ' their', ' did', ' them', 'ach', ' dog', ' played', ' together']
  LATCH[ 2 ~' he'     ] ( 6 triggers): [' he', ' sad', ' tim', ' max', ' his', ' fa']
  LATCH[ 3 ~' timmy'  ] ( 7 triggers): [' timmy', ' boy', ' play', ' outside', 'own', 'udd', ' toy']
  LATCH[ 5 ~' her'    ] (12 triggers): [' her', ' lily', ' she', 'au', 'lily', ' kne', ' mom', ' because', ' girl', ' mommy']

Compact Joint-Pruned @  251.6 KB ( 8,879 cl,  62,402 W + 1,914 W_st) | Val-2KB: 1.573 (T1 40.4%, T3 53.3%) | Val-12KB: 1.397 (T1 40.5%, T3 56.7%)
  + 2-Ep Masked Recalib @  251.6 KB ( 8,879 cl,  62,401 W + 1,913 W_st, 256 us/tok) | Val-2KB: 1.512 (T1 40.9%, T3 55.4%) | Val-12KB: 1.333 (T1 41.2%, T3 58.3%)

Prompt 'once upon a time, there was a little boy named max.'
  [GREEDY-FULL ] -> once upon a time, there was a little boy named max. max loved to play with his toys all day long. one day, timmy's friend came over to play. his friend asked him why it was time to go home. he was sad and didn't know what to do.
  [GREEDY-251KB] -> once upon a time, there was a little boy named max. max loved to play with his toys. he was very happy and he was very sad and missing. he was so happy and he always remembered the candy.
Prompt 'lily and max went to the park.'
  [GREEDY-FULL ] -> lily and max went to the park. they saw a big, clean and sharents had to be careful and stayed still liked to hide behind a tree. the sun was shining and the zoo.
Prompt 'once upon a time, there was a little dragon named zorb.' (unseen entity)
  [INT-K4-251KB] -> once upon a time, there was a little dragon named zorb. he was very happy and he was so happy and he kept flying. he was able to help him. "i can't!" he asked. "maybe here," he said.

--- Learned Votes from 100% Unsupervised State Bits (ZERO Hand-Coded Word Lists!) ---
  PARITY['"']          -> BOOST: ' my'(+252), '?'(+252), ' will'(+252), "on't"(+252), ' your'(+248), "'t"(+244) | SUPPRESS: ' his'(-256), ' her'(-252), '\n\n'(-252)
  LATCH[1~' they']     -> BOOST: ' their'(+220), ' together'(+188), 'oud'(+156), ' they'(+136), 'ings'(+124), ' them'(+120)
  LATCH[2~' he']       -> BOOST: ' him'(+148), ' his'(+120), ' he'(+116), ' max'(+88)
  LATCH[5~' her']      -> BOOST: ' her'(+212), ' she'(+196), ' hug'(+112), ' told'(+100)
  POS[>=42]            -> BOOST: '\n\n'(+240), '\n'(+200), ' end'(+140) | SUPPRESS: ' upon'(-236), ' named'(-196)
```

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

Full verbatim run logs for all twenty-nine iterations and controls are saved in [`logs/`](logs/).

## Running Locally

```bash
pip install torch datasets numpy
python3 tsetlin_lm_v5_quadratic.py        # 6-phrase byte-level corpus
python3 tsetlin_lm_v7_tinystories.py      # 120k TinyStories (byte-level coalesced TM)
python3 tsetlin_lm_v8_recurrent.py        # 120k TinyStories (byte-level recurrent state + story echo)
python3 tsetlin_lm_v9_syntactic.py        # 120k TinyStories (BPE-256 + unsupervised boolean POS + recurrent state)
python3 tsetlin_lm_v10_deep_pos.py        # 620k TinyStories (2-layer Popcount-POS + BPE-512 + direct W_state)
python3 tsetlin_lm_v11_boltzmann.py       # 620k TinyStories (pure-integer Q16 Boltzmann Tsetlin + masked int8 recalib)
python3 tsetlin_lm_v12_unsupervised_latches.py --mode compact251  # 620k TinyStories (ZERO-heuristic 16B latches, native 251.6 KB)
python3 tsetlin_lm_v12_unsupervised_latches.py --mode full        # 620k TinyStories (ZERO-heuristic 16B latches, full + 442/1024 KB)
python3 v13_reasoning_binding_probe.py --probe all                # Walls 2 & 3 probes: Dyck-2, 1-hop binding, 2-hop <thought> (or --probe 1|2|3a|3b)
python3 wt2_bpe1024.py                                            # Build & cache lossless WikiText-2 BPE-1024 scaling splits (1MB / 4MB / 10.9MB)
python3 benchmark_wt2_controls.py --mode mkn                      # WikiText-2 Modified Kneser-Ney 4-gram control (unpruned & 2MB/4MB pruned)
python3 benchmark_wt2_controls.py --mode tf_full_4mb              # WikiText-2 CleanGPT FP32 Causal Transformer control (3.88 MB, 1.02M params)
python3 tsetlin_lm_v14_semantic_scale.py --arch v12_flat --scale full      # WikiText-2 C99 zero-float Boltzmann Tsetlin (1m|4m|full)
python3 tsetlin_lm_v14_semantic_scale.py --arch v14_semantic --scale full  # WikiText-2 C99 Hierarchical Semantic Tsetlin (1m|4m|full)
python3 wt_bpe8192.py                                                      # Build & cache lossless Word-Boundary BPE-8192 (WT2)
python3 tsetlin_lm_v15_factorized.py --scale wt2 --epochs 4 --budgets 4,8          # v15 Whole-Word Factorized Concept Tsetlin on WT2 (10.9 MB)
python3 tsetlin_lm_v15_factorized.py --scale wt103_50m --epochs 4 --budgets 4,8,16 # v15 scaled 5x to WikiText-103 (50.0 MB, 12.62M tokens)
python3 benchmark_v15_controls.py --mode mkn_wt2_8k                                # Matched BPE-8192 MKN-4 control on WT2
python3 benchmark_v15_controls.py --mode tf_wt103_4mb --steps 7200                 # Matched 3.88 MB CleanGPT control on 50 MB WT103
python3 tsetlin_lm_v16_attention.py --scale wt2 --epochs 4 --budgets 4,8           # v16 4-Head Bitwise POPCNT Attention on WT2 + retrieval probe
python3 tsetlin_lm_v16_attention.py --scale wt103_50m --epochs 4 --budgets 4,8,16  # v16 4-Head Bitwise POPCNT Attention on 50 MB WT103
python3 v17_unified_qa_reasoning.py                                                # v17 Unified POPCNT Span-Attn + Dynamic Role-CAM + <thought> QA suite
python3 v18_anaphora_coref_reasoning.py                                            # v18 Unsupervised Latch-CAM Coreference + Double-Anaphora 2-Hop QA suite
python3 tsetlin_lm_v19_multihot.py --scale wt2 --stage all --epochs 4 --p2-epochs 3 --budgets 4,8       # v19 Multi-Hot + Error-Driven Splitting on WT2 (10.9 MB)
python3 tsetlin_lm_v19_multihot.py --scale wt103_50m --stage all --epochs 4 --p2-epochs 3 --budgets 4,8,16 # v19 scaled 5x to WikiText-103 (50.0 MB)
python3 v19_winograd_multihot_coref.py                                             # v19 Track 2: Multi-Hot + Error-Split Same-Latch Winograd Coreference QA
python3 tsetlin_lm_v20_unified.py --scale wt2 --stage all --p3-epochs 3 --budgets 4,8                   # v20 Unified Multi-Hot + Error-Split + 4-Head POPCNT Attn (WT2)
python3 tsetlin_lm_v20_unified.py --scale wt103_50m --stage all --p3-epochs 3 --budgets 4,8,16          # v20 Unified Engine on 50 MB WikiText-103 (requires v19 checkpoints)
python3 tsetlin_lm_v21_grounded_qa.py --stage all                                                       # v21 Grounded SQuAD + 5-Domain CoQA on Frozen v20 + CleanGPT control
python3 tsetlin_lm_v22_entailment.py --full-nli --stage all                                             # v22 Pass-4D Entailment & Contradiction (MNLI/SNLI/BoolQ/CoQA + WT103 CG)
python3 tsetlin_lm_v23_generative_sft.py --stage all                                                    # v23 Pass-4E Generative SFT & Instruction Following (Dolly/Alpaca/Tulu/IFEval + CleanGPT)
python3 tsetlin_lm_v24_stacked_depth.py --stage all                                                     # v24 Wall #4 Falsification: Frozen Stacked L1->L2 vs Equal-Byte Flat (WT2)
python3 tsetlin_lm_v25_credit_assignment.py --task all --epochs 16                                      # v25 Option-A Kill-Test: Pure-Integer Int-eProp + Int-TP/Int-DFA (Nested-SVA & Dyck-2)
python3 tsetlin_lm_v26_prose_bridge.py --track all --wt2-epochs 2 --ts-epochs 12                        # v26 Open-Domain Prose Bridge: v20 + v25 Int-eProp + Int-TP (WT2 + TinyStories)
python3 tsetlin_lm_v27_stage2_steering.py --stage all --epochs 2                                        # v27 Joint Stage-1 + Stage-2 Recurrent Entity Steering (WT2 4M / 8M / Full)
python3 tsetlin_lm_v29_compositional.py --max-toks 0 --epochs 2 --only q4,q4_tok                        # v29 Compositional Upgrades: Sparse signed int4 L1 + TokEmb (WT2 Full, 0 FP)
make -C v28_scaling test-cpu && make -C v28_scaling test-gpu                                            # v28/v29 Wall #3 Scaling Stack: CMS 0-FP + 5-way CPU/GPU bit-exact parity (see v28_scaling/README.md)
python3 tsetlin_lm_v33_binary.py --mode all --train-toks 400000                                        # v33 Native Binary-Output Tsetlin LM: ECOC vs Semantic Binary Tree vs ABT + Byte (0 FP)
python3 tsetlin_lm_v33_1_stacked.py --mode band --train-toks 400000                                    # v33.1 Pure Dynamic BS-CTM: pool-split, depth-banded d0-7 vs d8+, L1->L2 stack (0 FP)
python3 tsetlin_lm_v33_2.py --mode run --preset 2t_4k_512 --train-toks 2000000 --attn-win 1024 --h2-win 128 --h3-win 2048 --h3-scale 64 # v33.2 Sparse 3-Tier 4-Head BS-CTM (uint16[2] + H0-H3 POPCNT/cache, 0 FP)
make -C v28_scaling test-v33_3 && OMP_WAIT_POLICY=PASSIVE python3 v28_scaling/v33_3_fineweb_gate.py --data-dir v28_scaling/v28_data --out-dir v28_scaling/v28_results # v33.3 OpenMP 16 MB FineWeb-Edu gate (0 FP)
python3 v34_credit_compass.py --mode verify && python3 v34_credit_compass.py --mode run --group all         # v34 FP32 credit & expressivity compass (WT2 Stage-1 Cls)
make -C v28_scaling test-v34 && python3 v28_scaling/v34_mingru_gate.py --data-dir v28_scaling/v28_data --out-dir v28_scaling/v28_results # v34 minGRU-4L 16 MB FineWeb-Edu scaling & quant gate
python3 benchmark_v10_vs_deltanet.py      # Matched control: v10 vs ~266k Ternary & FP32 Gated-DeltaNet
python3 benchmark_kneser_ney_control.py   # Matched control: Modified Kneser-Ney 3/4/5/6-gram (unpruned & 251 KB pruned)
```
