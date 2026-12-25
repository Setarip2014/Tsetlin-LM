# Wall 2 Kill-Test — Pure-Integer Distributional Concept Bitboards (`concept-tm/`)

Head-to-head empirical benchmark of **100% pure-integer (`0 FP`, `0 backprop`, `0 Adam`, `0 BPTT`)** sparse binary concept bitboards (`K = 32` active bits out of `M = 512`, `64 B/concept`, `POPCNT` overlap) against size-matched native C99 FP32 Backprop Skip-Gram (SGNS) and Contextual CBOW MLPs.

## Gate 0 Verification (`concept_tm.c` & `concept_tm`)
- **Zero Floating Point (`FP=0`):** `0` grep matches for `\b(float|double|exp|log|tanh|sqrt)\b` in `concept_tm.c`; `0` FP CPU instruction mnemonics in `objdump -d concept_tm`.
- **Clean Strict Build:** Compiles cleanly with `-O3 -std=c99 -Wall -Wextra -Werror -march=native`.
- **Bit-Exact Determinism:** Repeated `200K`-word `tm_ctx` runs produce identical `WEIGHT_HASH = 0xc40583d8e84b17df`.

## Build & Reproduce
```bash
# 1. Build 10M-word corpus (V=8192, TinyStories + Cosmopedia), synonym/paraphrase/polysemy sets, and 3 continual domains
python3 prep_wall2_data.py

# 2. Compile pure-integer C99 concept encoder and FP32 neural baseline
gcc -O3 -std=c99 -Wall -Wextra -Werror -march=native -o concept_tm concept_tm.c
gcc -O3 -std=c99 -Wall -Wextra -Werror -march=native -ffast-math -o baseline_concept_nn baseline_concept_nn.c -lm

# 3. Example runs (2-Hop Reflective SimHash -> Causal/Masked Contextual Tsetlin)
./concept_tm --mode simhash --reflective 1 --data-dir data --max-train 10000000 --save-codebook data/cb_simhash2_10m.bin --arm w2_simhash2_10m
./concept_tm --mode tm_ctx --causal 1 --data-dir data --ref-codebook data/cb_simhash2_10m.bin --max-train 6000000 --arm w2_tm_ctx_causal_6m
```

---

## Test 1 & Test 2A/2B — Static Intrinsic Alignment & Zero-Shot Synonym Transfer (`10M` words, `results_w2_wave1.json`)

- **Test 1:** `85` verified synonym pairs vs `340` rank-matched (`±300`) random negatives; `24` zero-word-overlap paraphrase pairs vs `48` negatives.
- **Test 2A (Anti-ELIZA 8-Class Real-Sentence Transfer):** Occam-capped (`max_inc <= 2`) Pure-Tsetlin classifier trained strictly on Set A (`56` words, `1,951` val contexts) -> evaluated macro-balanced **zero-shot on Set B** (`54` completely disjoint unseen synonyms, `1,371` val contexts).
- **Test 2B (6-Class 2-Slot Compositional Rule Transfer):** Pure-Tsetlin trained on `[z(slot1) || z(slot2)]` over `Set A × Set A` -> evaluated **zero-shot on `Set B × Set B`** (`0%` word overlap in either slot).

| Arm | FP | Footprint | Train CPU | Syn AUROC | Syn / Rnd Ov | Rec@10 | Rec@50 | Para AUROC | 8-Cls ZS (Set B) | 2-Slot Comp ZS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `w2_raw_hv` (Null control) | `0` | 512 KiB | 0.00s | 0.5320 | 2.17 / 2.01 | 0.0% | 1.2% | 0.4331 | 22.40% | 25.17% |
| `w2_tm_contrastive_10m` | `0` | 4.00 MiB | 61.01s | 0.6435 | 8.23 / 4.19 | 5.9% | 10.6% | 0.7296 | 31.48% | 38.65% |
| `w2_simhash_10m` (1-hop RI) | `0` | 512 KiB | **4.39s** | **0.8820** | 8.65 / 2.40 | 35.3% | 52.9% | 0.7408 | 57.56% | 75.88% |
| **`w2_simhash2_10m` (2-hop Reflective)** | **`0`** | **512 KiB** | **8.11s** | **0.8807** | **9.98 / 2.56** | **36.5%** | **51.8%** | **0.7712** | **76.26%** | **88.29%** |
| `w2_nn_sgns_10m_bin` (FP32 -> 32/512) | FP32 | 512 KiB* | 35.66s | 0.9195 | 9.20 / 2.43 | 34.1% | 52.9% | 0.8689 | 72.55% | 92.55% |
| `w2_nn_sgns_10m` (FP32 continuous) | FP32 | 4.00 MiB | 35.66s | 0.9601 | 0.60 / 0.18† | 41.2% | 63.5% | 0.9071 | 96.30%‡ | 99.29%‡ |

*\*`w2_nn_sgns_10m_bin` trains at 4.00 MiB FP32 then projects to a 512 KiB 32-of-512 binary codebook. †Cosine similarity. ‡Continuous linear probe.*

**Key Takeaways (Tests 1 & 2):**
1. **Anti-ELIZA Kill-Test Passed (`0 FP`):** 2-hop Reflective Pure-Integer SimHash (`w2_simhash2_10m`, `512 KiB`, `8.11s`) hits **`76.26%`** zero-shot 8-class synonym transfer (beating binarized FP32 Backprop SGNS's `72.55%` by `+3.71%` in `4.4×` less CPU time) and **`88.29%`** zero-shot 2-slot compositional rule transfer (`+63.12%` above null control, `0%` word overlap in either slot).
2. **Occam Cap Is Mandatory:** Uncapped `DownstreamTM` memorized 20–28 active bits of single Set A words (`7.14%` ZS); Occam-capping sparse clauses to `max_inc <= 2` unlocked `76.26%` / `88.29%` zero-shot transfer.
3. **Anchor-Free Contrastive Tsetlin (`tm_contrastive`) Partially Collapsed (`0.6435` AUROC, `BIT_BAL = 29.8%`):** Locally anchored Reflective SimHash is far cleaner and stronger than naive local bit-pulling.

---

## Wave 2 — Contextual Encoders (`~4.1–4.6 MiB`, Wall-Clock Matched `~240s` CPU, `results_w2_wave2.json`)

Both `tm_ctx` (`0 FP`, Dual-Key MoE + Trunk) and `cbow_ctx` (`FP32` Adam MLP) predict the `32/512` `cb_simhash2_10m.bin` bitboard of a **hidden target word** strictly from surrounding context.

| Arm | FP | Size | Words (Wall) | 1-Core Encode | Val Bit Ov / 32 | Para AUROC | Polysemy Sep | Masked-Target ZS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `w2_tm_ctx_causal_6m` | `0` | 4.64 MiB | 6.0M (229.9s) | **29.16 µs/tok** | 6.77 (3.4× rnd) | **0.8016** | 85.68% | 32.55% |
| `w2_tm_ctx_masked_6m` | `0` | 4.64 MiB | 6.0M (240.8s) | **29.23 µs/tok** | 9.23 (4.6× rnd) | 0.7934 | **88.28%** | **33.84%** |
| `w2_nn_cbow_causal_1.5m` | FP32 | 4.07 MiB | 1.5M (239.1s) | 102.24 µs/tok | **10.86** | — | 70.05% | — |
| `w2_nn_cbow_masked_1.5m` | FP32 | 4.25 MiB | 1.5M (264.2s) | 106.54 µs/tok | **13.78** | — | 68.49% | — |

**Diagnosis:** `tm_ctx` is **`3.51–3.64×` faster** on 1 CPU core (`29.2` vs `102–107 µs/tok`), lifts zero-overlap paraphrase AUROC (`0.7712 -> 0.8016`), and cleanly disambiguates polysemous senses (`85.7–88.3%` separation vs `68.5–70.1%`). Its lower raw masked-word bit overlap (`9.23` vs `13.78/32`) has a clear structural cause: `tm_ctx` clauses still read **orthogonal random `HV[tok]`** instead of reading the learned `512`-bit `z_static` concept bitboards of context words.

---

## Test 3 — Continual Concept Retention (`A → B → C`, ZERO Task IDs, ZERO Replay, `results_w2_test3{a,b}.json`)

Sequential stream: **Domain A** (Nature/Animals, `1.16M`) → **Domain B** (People/Society, `1.20M`) → **Domain C** (Science/Tech, `1.20M`), `0%` document overlap.

### Sparse Per-Word Encoders (Domain Synonym AUROC)
| Arm | FP | Size | Train CPU | A@1 → A@3 (Forget A) | B@2 → B@3 (Forget B) | C@3 | 3-Dom Avg |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`c3_simhash` (0 FP)** | **`0`** | **512 KiB** | **1.46s** | 0.9688 → 0.9603 (+0.0085) | 0.8747 → 0.8830 (-0.0083) | 0.8102 | **0.8845** |
| `c3_tm_contrastive_cons` | `0` | 4.00 MiB | 23.40s | 0.8044 → 0.8321 (-0.0277) | 0.7787 → 0.7923 (-0.0136) | 0.6686 | 0.7643 |
| `c3_nn_sgns_adam_1.2m` | FP32 | 4.00 MiB | 14.26s | 0.9280 → 0.9847 (-0.0567) | 0.9517 → 0.9739 (-0.0222) | 0.9419 | **0.9668** |
| `c3_nn_sgns_sgd_1.2m` | FP32 | 4.00 MiB | 5.93s | 0.9348 → 0.9609 (-0.0261) | 0.9216 → 0.9491 (-0.0275) | 0.8902 | 0.9334 |

### Contextual Encoders (`CTX_OV` / 32 under TinyStories → Cosmopedia Science Register Shift)
| Arm | FP | Size | Words/Dom (Wall) | 1-Core Encode | A@1 → A@3 (Forget A) | B@2 → B@3 (Forget B) | C@3 | 3-Dom Avg |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `c3_tm_ctx_nocons_1.2m` | `0` | 4.64 MiB | 1.2M (146.4s) | 31.26 µs/tok | 7.84 → 4.52 (+3.32) | 5.98 → 4.58 (+1.40) | 5.45 | 4.85 |
| `c3_tm_ctx_cons_1.2m` | `0` | 4.64 MiB | 1.2M (148.1s) | 32.14 µs/tok | 7.91 → 4.44 (+3.47) | 6.03 → 4.56 (+1.47) | 5.51 | 4.83 |
| `c3_tm_ctx_600k` | `0` | 4.64 MiB | 600K (80.6s) | **30.56 µs/tok** | 8.31 → 4.40 (**+3.91**) | 5.65 → 4.50 (**+1.15**) | 5.51 | 4.80 |
| `c3_nn_cbow_adam_600k` | FP32 | 4.07 MiB | 600K (340.2s) | 97.39 µs/tok | 12.19 → 7.69 (+4.50) | 10.02 → 7.64 (+2.37) | 9.01 | **8.11** |

**Honest Verdict on Test 3:**
- Both sparse per-word concept tables (`SimHash` in `1.46s` and `SGNS` in `14.26s`) retain Domain A & B cleanly with near-zero forgetting (`SimHash` is `9.8×` faster at `512 KiB`, `0 FP`).
- Under the sharp register shift from TinyStories (`A/B`) to Cosmopedia Science (`C`), **both** contextual models experience forgetting. `tm_ctx` runs `4.22×` faster in training, `3.19×` faster in 1-core decode, and loses fewer absolute bits (`+3.91 / +1.15` vs `+4.50 / +2.37`), while `--consolidate 1` did not engage because `CTX_POLAR` peaked near `~50` (below its hardcoded `96` threshold) and the always-on `512`-clause shared trunk overwrote across registers.

---

## Wall 2.5 — Surgical `tm_ctx` Upgrades (GO Gate PASSED, `results_w25_wave2.json` & `results_w25_test3.json`)

Four surgical pure-integer (`0 FP`, `ASM_FP=0`) upgrades to `tm_ctx`:
1. **Direct `z_static` (`32/512`) + Concept-Space `z_slow` Inputs (`--ctx-zstatic 1`):** Positive-literal sparse concept clauses (`max_inc <= 2`) replace orthogonal random `HV[tok]`, giving contextual clauses direct synonym transfer.
2. **Concept-Medoid + Topic Dual Routing (`--route-concept 2`, `--c-trunk 0`):** Pure-integer balanced Top-32 k-medoids route content words to semantic clusters (`37.6–43.5%` synonym same-bucket alignment vs `3.1–6.3%` random) and XOR stopwords with topical `z_slow_bkt`, isolating TinyStories from Cosmopedia Science without an unrouted trunk.
3. **Exact `8:1` Bayesian Tsetlin Sampling + `int8` Readout (`--w-bits 8`):** Replaces `1:1` hardest-negative hammering (`v* = T(2p-1)`) with exact `8:1` uniform negative sampling (`v* = T(9p-1)/(7p+1)`), unlocking `+2.1–2.3` full bits of overlap while auto-vectorizing `int8` votes (`8.91 µs/tok`).
4. **Active Maturity Consolidation (`--consolidate 1|2 --cons-thresh 32..48`):** Consolidates `78.8–86.5%` of mature clauses instead of Wall 2's dead `96` switch.

### Wall 2.5 Wave A — Full `6M`-Word Contextual Benchmark (`results_w25_wave2.json`)
| Arm | FP | Size* | Words (Wall) | 1-Core Encode | Val Bit Ov / 32 | Para AUROC | Polysemy Sep | Masked-Target ZS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `w2_tm_ctx_masked_6m` (Wall 2) | `0` | 4.64 MiB | 6.0M (240.8s) | 29.23 µs/tok | 9.23 | 0.7934 | 88.28% | 33.84% |
| **`w25_tm_ctx_masked_moe_6m`** | **`0`** | **4.63 MiB** | **6.0M (95.2s)** | **8.91 µs/tok** | **11.49** | **0.7968** | 66.68% | **44.33%** |
| `w25_tm_ctx_masked_nolex_6m` | `0` | 3.57 MiB | 6.0M (206.2s) | 16.34 µs/tok | 11.23 | 0.7816 | 77.09% | **45.21%** |
| `w25_tm_ctx_masked_lex512_6m` | `0` | 4.07 MiB | 6.0M (212.4s) | 16.75 µs/tok | 11.43 | 0.7795 | 78.90% | 43.19% |
| `w25_tm_ctx_causal_lex512_6m` | `0` | 4.07 MiB | 6.0M (330.2s) | 23.47 µs/tok | 8.87 | 0.7703 | **79.96%** | 42.43% |
| `w2_nn_cbow_masked_1.5m` (FP32) | FP32 | 4.25 MiB | 1.5M (264.2s) | 106.54 µs/tok | **13.78** | — | 68.49% | — |

*\*Wall 2.5 `Size` honestly includes the `512 KiB` `z_static` codebook + medoid prototypes.*

### Wall 2.5 Wave B — Test 3 Continual Concept Retention (`600K`/dom, ZERO Replay, `results_w25_test3.json`)
| Arm | FP | Size | Train CPU | 1-Core Encode | A@1 → A@3 (Forget A) | B@2 → B@3 (Forget B) | C@3 | 3-Dom Avg |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `c3_tm_ctx_600k` (Wall 2) | `0` | 4.64 MiB | 80.6s | 30.56 µs/tok | 8.31 → 4.40 (+3.91) | 5.65 → 4.50 (+1.15) | 5.51 | 4.80 |
| `c3_nn_cbow_adam_600k` (FP32) | FP32 | 4.07 MiB | 340.2s | 97.39 µs/tok | 12.19 → 7.69 (+4.50) | 10.02 → 7.64 (+2.37) | 9.01 | 8.11 |
| `c3_w25_moe_nocons_600k` | `0` | 4.63 MiB | 53.3s | 9.33 µs/tok | 10.70 → 9.94 (+0.76) | 8.81 → 8.52 (+0.29) | 8.19 | **8.88** |
| **`c3_w25_moe_cons1_600k`** | **`0`** | **4.63 MiB** | **20.9s** | **8.79 µs/tok** | **10.41 → 10.39 (+0.02)** | **8.52 → 8.50 (+0.02)** | **7.73** | **8.87** |
| **`c3_w25_moe_cons2_600k`** | **`0`** | **4.63 MiB** | **19.4s** | **9.02 µs/tok** | **10.15 → 10.19 (-0.04)** | **8.27 → 8.27 (+0.00)** | 7.55 | 8.67 |

**Wall 2.5 Verdict (GO → Wall 3):** Pure concept-routed `tm_ctx` (`w25_tm_ctx_masked_moe_6m`, `c3_w25_moe_cons1_600k`) passes both GO criteria cleanly — lifting masked bit overlap to **`11.49/32`** at **`8.91 µs/tok`** (**`11.96×` faster than FP32 CBOW**), pushing masked-target zero-shot accuracy to **`44.33–45.21%`**, and **beating FP32 Adam on 3-domain continual retention (`8.87` vs `8.11` Avg, `+0.02/+0.02` vs `+4.50/+2.37` forgetting, `16.3×` faster training, `11.1×` faster decode)**.

---

## Codebook-Resolution Upgrade (`105M` Diverse Corpus, `cb_build.c`, `results_cb*.json`)

To address the TinyStories co-hyponym ceiling (`cat/squirrel=18 > cat/kitten=13`, `whale/frog=14 > whale/fish=13`), `cb_build.c` (`0 FP`, `ASM_FP=0`, strict `-Werror`) builds explicit integer co-occurrence matrices over a **`105,131,793`-token** diverse corpus (`prep_wide_corpus.py`: `10M` TinyStories-mix + `45M` FineWeb-Edu + `35M` Wikipedia + `15M` UltraChat; `15.09%` `<unk>` under the TinyStories-derived `V=8192` vocabulary) and tests four integer weighting families (`w0` linear, `w1` sublinear `1+ilog2(c)`, `w2` integer Q8 PPMI with `c^(3/4)` smoothing, `w3` PPMI × sublinear count) and directional layouts (`a0` symmetric 16+16 vs `a1` 4-quarter directional left/right bands).

> **Format note:** `cb_build.c` writes standard `CB51` headers encoding `M ∈ {512, 1024}`. The first pass below holds `M=512, K=32` (`64 B/word`); the subsequent `M=1024, K=64` (`128 B/word` = two 64-byte cache lines) pass breaks the recall-margin vs. specificity trade-off cleanly. `ts_w0_a0` bit-exactly reproduces `cb_simhash2_10m.bin` (`WEIGHT_HASH = 0x096209d180918ea5`).

### Intrinsic Resolution & Downstream Transfer (`M=512, K=32`, `results_cb_*.json`, `results_cbw3_*.json`)

| Arm | Corpus | Weight / Layout | Build CPU | Syn AUROC | Strict 1/5 | B→A 1-NN | Triples | W2 Para AUROC | W2 8-Cls ZS | W3 T1 (`t0`) | W3 T2 2-hop | W3 3-hop |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ts_w0_a0` (`simhash2_10m` ref) | 10M TS | Linear / sym | 16.8s | 0.8807 | 682 | 714 | 3/12 | 0.7712 | 76.26% | **74.66%** (36.1%) | **66.33%** | 52.00% |
| `ts_w0_a1` | 10M TS | Linear / asym | 17.3s | 0.8897 | 764 | **774** | 6/12 | 0.7491 | **76.37%** | 58.83% | 45.66% | 52.00% |
| `wide_w0_a0` | 105M wide | Linear / sym | 30.4s | 0.9161 | 776 | 574 | 3/12 | — | — | 58.66% | 44.00% | 51.25% |
| `wide_w0_a1` | 105M wide | Linear / asym | 26.1s | 0.9126 | **800** | 663 | 5/12 | — | — | 48.83% | 45.16% | 48.25% |
| `wide_w1_a0` | 105M wide | Sublin TF / sym | 30.1s | 0.8238 | 776 | 690 | 6/12 | — | — | — | — | — |
| `wide_w2_a0` | 105M wide | PPMI / sym | 31.3s | 0.9077 | 717 | 611 | 5/12 | — | — | — | — | — |
| **`wide_w3_a0` (M=512 Winner)** | **105M wide** | **PPMI×TF / sym** | **32.2s** | **0.9275** | **800** | **757** | **7/12** | **0.8498** | 69.46% | 63.16% (44.4%) | 46.50% | 49.25% |
| `wide_w3_a0_r0` (1-hop) | 105M wide | PPMI×TF / sym | 26.5s | 0.9146 | 752 | 649 | **8/12** | — | — | 49.00% | 45.00% | 48.75% |
| `wide_w3_a1` | 105M wide | PPMI×TF / asym | 27.3s | 0.8965 | 741 | 660 | 5/12 | 0.7816 | 64.41% | 54.00% (**48.1%**) | 45.16% | **53.25%** |

### Breaking the Codebook Paradox — `M = 1024, K = 64` (`128 B/word`, `results_cb_*m1024*.json`)

Stepping from `M=512, K=32` (`64 B`) to `M=1024, K=64` (`128 B` = two 64-byte cache lines, `0 FP`, `ASM_FP=0`, `--M 1024 --K 64`) doubles POPCNT synonym-vs-random bit margin (`+5.80 → +11.34` bits) while simultaneously lifting strict 1-of-5, 8-class zero-shot B→A 1-NN, and Set-A→Set-B 3-category synthesis separability:

| Arm | Corpus | Weight / Layout / Win | Build CPU | Syn AUROC | Strict 1/5 | Syn / Rnd Ov (Margin) | B→A 1-NN | B→A Centroid | Triples |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ts_w0_a0` (`M=512` ref) | 10M TS | Linear / sym / w4 | 16.8s | 0.8807 | 682 | 9.98 / 2.56 (+7.42) | 714 | — | 3/12 |
| `wide_w3_a0` (`M=512` ref) | 105M wide | PPMI×TF / sym / w4 | 32.2s | 0.9275 | 800 | 8.05 / 2.25 (+5.80) | 757 | — | **7/12** |
| `ts_m1024_w0_a0` | 10M TS | Linear / sym / w4 | 12.8s | 0.9123 | 741 | **19.31** / 4.78 (**+14.53**) | 680 | 648 | 5/12 |
| `wide_m1024_w0_a0` | 105M wide | Linear / sym / w4 | 35.7s | 0.9197 | 764 | 18.05 / 5.04 (+13.01) | 648 | 629 | 4/12 |
| `wide_m1024_w0_a1` | 105M wide | Linear / asym / w4 | 31.9s | **0.9496** | 847 | 17.67 / 5.20 (+12.47) | 672 | 629 | 4/12 |
| `wide_m1024_w2_a0` | 105M wide | PPMI / sym / w4 | 35.7s | 0.8965 | 764 | 15.17 / 5.06 (+10.11) | 727 | 703 | 5/12 |
| **`wide_m1024_w3_a0` (Unified v2 Default)** | **105M wide** | **PPMI×TF / sym / w4** | **35.9s** | **0.9245** | **847** | **15.96 / 4.62 (+11.34)** | **805** | 703 | 6/12 |
| `wide_m1024_w3_a0_win2` | 105M wide | PPMI×TF / sym / w2 | 24.2s | 0.9369 | 811 | 15.18 / 4.55 (+10.63) | **805** | 740 | 5/12 |
| `wide_m1024_w3_a1` | 105M wide | PPMI×TF / asym / w4 | 35.9s | 0.9186 | 811 | 14.68 / 4.50 (+10.18) | 740 | **796** | 6/12 |
| `wide_m1024_w3_a1_win2` | 105M wide | PPMI×TF / asym / w2 | 25.3s | 0.9353 | **858** | 14.29 / 4.48 (+9.81) | 740 | 740 | 4/12 |

### Honest Trade-Off Diagnosis
- **Clear intrinsic & margin wins at `M=1024, K=64`:** `wide_m1024_w0_a1` hits **`0.9496`** synonym AUROC (`0 FP`, `31.9s`, `+0.0301` above binarized FP32 SGNS `0.9195` and within `0.0105` of continuous FP32 SGNS `0.9601`). `wide_m1024_w3_a0` (`35.9s`, `hash 0x9f9d41a65ecd9d12`) provides the best joint retrieval + classification balance: strict 1-of-5 climbs `800 → 847/1000`, B→A 1-NN climbs `757 → 805/1000`, synonym-vs-random POPCNT margin nearly doubles (`+5.80 → +11.34` bits), and Set-A→Set-B 3-category synthesis separability jumps from `12/18 (66.7%)` to `15/18 (83.3%)` (`17/18 = 94.4%` for `wide_m1024_w3_a1`).
- **Remaining domain-skew caveat:** Because `wide_train.u16` is ~80% formal Wikipedia/FineWeb-Edu, a few storybook place pairs (`hill/mountain`, `house/hut`) still carry higher formal-prose geographic overlap than `ts_m1024_w0_a0` (`3f_pl = 196/300` vs `220/300`), though `wide_m1024_w3_a0` achieves the highest 3-fact directional `rkey` ceiling (`210/300`) and dominates on prose BPB and unseen-synonym synthesis in `../unified-tm/`.

```bash
# Reproduce the 105M-word codebook upgrades (M=512 and M=1024)
python3 prep_wide_corpus.py
gcc -O3 -std=c99 -Wall -Wextra -Werror -march=native cb_build.c -o cb_build
bash run_cb_grid.sh
./cb_build --data data/wide_train.u16 --M 1024 --K 64 --weight 3 --asym 0 --reflective 1 --win 4 \
  --arm wide_m1024_w3_a0 --save data/cb_wide_m1024_w3_a0.bin --json results_cb_wide_m1024_w3_a0.json
```
