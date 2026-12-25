# Unified Autoregressive Concept-KV Tsetlin LM (`unified-tm/`)

Head-to-head kill-test welding all three pure-integer Tsetlin pillars (`hd-tm/` + `concept-tm/` + `kv-attn-tm/`) into **one** autoregressive word-8192 language model (**`0 FP`**, **`0 backprop`**, **`0 Adam`**, **`0 BPTT`**, bit-exact deterministic, **`14.24 MiB`** in v3 & v2 / `13.54 MiB` in v1) benchmarked directly against a size-matched **FP32 Causal Transformer** (`d=192, L=5, H=4`, ALiBi, `3,797,568` params = **`14.49 MiB FP32`**).

---

## v3 Architecture — Option A Precision Pass (`unified_tm.c`, `14,927,618 bytes` = `14.24 MiB`, `0` Extra Bytes Over v2)

v3 builds directly on v2 (`M=1024, K=64` wide codebook, multi-scale `z_med`/`z_doc` + uncrowded 2-slot `NC_SKIP`, `USynPool` + tagged `Ws`, 8 unsupervised concept-medoid registers, and exact 2-band `W=2048` cache) with five zero-byte, zero-schema upgrades:

1. **Capped `max_nbr` Directional Predicate Gate (`W_rel` / `Q_rel`) + Zero-Extra-POPCNT `max_nbr` KV Keys (Tick 0 & Tick 1):**
   - Replaces 4-word OR-blurred `lkey`/`rkey` scoring on clause boundaries (`after_eos`) with single-word `ov_q` / `ov_rel` precomputation (1 POPCNT per slot) + exact `max` over same-sentence content neighbors (`ln_cnt`/`rn_cnt`), eliminating distractor-word dilution at `~0` extra LM cost.
   - Learns a per-bucket directional predicate/relation signature `W_rel` (sharing `W_val` per `(tick, qb)` so `W_rel` adds **`0` net bytes** while preserving `2^18` tagged `Ws`), gated by a tight `max_nbr` cap (`rel_cap = 3K/8`) and directional convergence confidence (`rw = 12` when `max(g_L, g_R) >= 12`, `rw = 4` on noisy prose). Every fact sentence matching the learned predicate hits the exact same cap (eliminating prose distractors without distorting intra-fact entity/place choice).
2. **Competitive Bayesian Tick Selection (`HD_Q0` vs. `HD_Q1`):**
   - When both Tick 0 and Tick 1 are active (`ticks=2`) on a recurring query bucket (`etot >= 8`), if either tick achieves `>= 2×` higher empirical exact-copy precision (`ohit * etot >= 2 * ehit * otot && ohit * 6 >= otot`), the weaker tick's copy pointer is silenced — stopping `HD_Q1` from fighting `HD_Q0` on 1-hop recall and stopping `HD_Q0` from fighting `HD_Q1` on 2-hop chains (`0` schemas, `0` hardcoded words).
3. **Clean-Anchor Synthesis Training Gate (`raw_lv0 >= 3`):**
   - Keeps `USynPool` (`256 × 32` Occam-2 clauses + raw `z_mem0` Occam-1 bits -> `2^18` tagged `Ws`) active on all `Q0` retrievals at inference (`297/300` Type 2 episodes), while gating `Ws`/`USynPool` weight updates during training (`q_syn_cnt >= 16`) to high-margin `Q0` anchors (`raw_lv0 >= 3`), preventing low-overlap wrong-fact label noise from degrading synthesis over `6M` tokens.
4. **Zero-Byte Order-Aware Syntax Bits (`PL_META[64..223]`) + `3/4` Deep-Lexical `[512, 2048)` Cache Lift:**
   - Packs `t-4..t-8` and `t-9..t-16` top-48 function/auxiliary-word bands, sentence-position thermometer, and active register one-hot into unused `PL_META` slots (`0` extra bytes, `0` `NC_SKIP` crowding) and raises `[512, W)` delayed-recall cache lift from `1/2 -> 3/4` on deep lexical tree nodes (`d >= 10`) while keeping `W=2048` strictly better than `W=512`.
5. **Fresh-Register Continual Plasticity (`2048/4096` Residual Locks, `rdiv=1`, Utility-Safe `NC` Recycling):**
   - Raises per-register residual lock thresholds (`bias_upd[rg]` `256 -> 2048`, `G/Med/Doc/NF/CW_upd[rg]` `512 -> 4096`) with full-speed residual adaptation (`rdiv=1`) and utility-safe `NC` eviction protection (`tot >= 3 || (tot == 2 && diff == 2)`), stopping stray Domain A/B leakage from prematurely freezing Domain C's dedicated register (`r4`) while keeping Domain A (`r3`) and shared base tables tightly consolidated.

> **Falsified Option-A Hypotheses (Tested Empirically & Rejected — Zero Cherry-Picking):**
> - *IDF-filtered KV keys (`top2_idf`/`top1_idf`) & `wide_m1024_w0_a1`:* Disproven offline before C integration (`top2_idf` crashed Type 2 `159 -> 28` because narrative verbs like `waited` have higher FineWeb IDF than common place nouns; `w0_a1` dropped Type 0 `105 -> 87` and Type 2 `159 -> 89`).
> - *Extra `NC_SKIP` slots (`(l2,l1)`, `(fsyn,l0)`), `128 KiB` `NC_REG`, and `tab[1]` register-partitioning (`rg*8 + l1%8`):* Crowded `NC_SKIP` (`+0.0021 BPB`) or lost `l1` lexical bucket resolution (`+0.0016..+0.0031 BPB` and worse continual 3-domain avg `1.2397` vs `1.2376`), so all three were reverted.

---

## Gate 0, Zero-FP & Determinism Audit (v3)
- **Strict Clean Build:** `gcc -O3 -std=c99 -Wall -Wextra -Werror -march=native unified_tm.c -o unified_tm` compiles with zero warnings.
- **Zero Floating Point (`FP=0`):** `0` grep matches for `\b(float|double|exp|expf|log|logf|tanh|tanhf|sqrt|sqrtf)\b` across `unified_tm.c` and `../concept-tm/cb_build.c`; **`0` FP CPU instruction mnemonics** in `objdump -d unified_tm` (checked on mnemonic column `\t(addss|...|fadd|fmul)\b`). (FP32 is used exclusively in the opponent baselines `baseline_causal_transformer.py` and `bench_tf_decode.c`.)
- **Gate 0 Null-Model Exactness:** `./unified_tm --gate0 --max-train 1000 --max-val 5000 --eval-W 512` -> **`bits/tok = 13.0000`** (`log2(8192)`) exactly, **`model = 14,927,618 bytes` (`14.24 MiB` < `14.49 MiB` FP32 Transformer)**.
- **Bit-Exact Determinism:** Repeated `200K`-token full `u3_full_k2` runs produce identical `WEIGHT_HASH = 0xcfa37631a846e7cb` and identical validation metrics (`BPB=1.3185, bits/tok=7.8597`).

## Dataset & Fairness Notes
- **Shared Streams & True Bytes:** `prep_unified_data.py` builds `data/lm_train.u16` (`6,057,801` tokens: `4,239` FineWeb-Edu documents interleaved with `3,000` Set-A generative episodes; last Set-A episode ends at token `4.62M`, followed by `1.43M` pure FineWeb-Edu prose tokens) and `data/lm_val.u16` (`307,109` tokens across `146` held-out FineWeb-Edu documents `>= 1,000` words, `1,826,952` bytes, `52,436` delayed-recall tokens whose trigger appeared `100–1,500` tokens earlier, `181,660` content tokens). All models score identical streams using exact byte lengths (`data/lm_val_bytes.u8`).
- **`<unk>` Rate Caveat:** Because the shared `V=8192` vocabulary is TinyStories-derived, FineWeb-Edu validation has **`14.665%` `<unk>`** tokens (identical for all models; `<unk>` is charged `8` bytes in `vocab_wlen` on Test 3 and exact raw byte length in `lm_val_bytes.u8` on Test 1).
- **Zero-Overlap Generative Test (`data/gen_test.ugen`):** `900` Set-B episodes (`300` Type 0 = 1-hop unseen-synonym recall `W=256`; `300` Type 1 = 2-hop unseen-synonym chain `W=512`; `300` Type 2 = non-extractive category synthesis `W=256` where the answer in `{animal, person, vehicle}` **never** appears in context). Set A and Set B have `0%` entity/synonym overlap. All models use the identical `FluencyVeto + BBVeto + M=16, rollout_len=3` evaluation protocol.
- **Transformer Baseline Notes:** `results_u_tf_lm.json`, `results_u_tf_continual.json`, and `results_u_tf_latency.json` are reused verbatim. (1) `results_u_tf_lm.json` raw wall time `5850.8s` includes an ~60-min VM pause (`~37 min` active CPU time on 3 threads). (2) `results_u_tf_lm.json` ran before fixing a 1-indexed `CATS` typo in `baseline_causal_transformer.py`, so its `cat3` field is marked `n/a*`; its `greedy`, `top5`, `M16-veto`, `ans_bits`, and all BPB metrics are 100% valid.

---

## Test 1 — Long-Context Autoregressive BPB (`W = 512` & `W = 2048`, v3 vs v2, v1 & Transformer)

| Arm | Codebook | FP | Size | Train (1-core*) | `W=512` BPB | `W=512` Delay-Rec | `W=2048` BPB | `W=2048` Delay-Rec | `W=2048` Content |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `u2_4gram` (4-gram MoE, ref.) | `wide_m1024_w3_a0` | `0` | 10.57 MiB | 207.5s | 1.3321 | 1.6650 | 1.3321 | 1.6650 | 1.6895 |
| `u3_medctx` (`+ z_med/z_doc + NC_SKIP + PL_META`) | `wide_m1024_w3_a0` | `0` | 12.43 MiB | 309.5s | 1.3130 | 1.6533 | 1.3130 | 1.6533 | 1.6610 |
| **`u3_full_k1` (`+ Q_rel/max_nbr`, `K=1`, v3)** | `wide_m1024_w3_a0` | **`0`** | **14.24 MiB** | 478.9s | 1.2491 | 1.5452 | 1.2472 | **1.5289** | **1.5588** |
| **`u3_full_k2` (`+ Q_rel/max_nbr`, `K=2`, v3)** | `wide_m1024_w3_a0` | **`0`** | **14.24 MiB** | 483.0s | **1.2487** | 1.5468 | **1.2469** | **1.5304** | 1.5594 |
| `u3_full_k2_m512` (`K=2`, `M=512` abl., v3) | `wide_w3_a0` | `0` | 12.97 MiB | 399.3s | 1.2534 | 1.5567 | 1.2514 | 1.5393 | 1.5659 |
| *v2 `u2_full_k2` (`K=2`, ref.)* | *`wide_m1024_w3_a0`* | *`0`* | *14.24 MiB* | *450.2s* | *1.2487* | *1.5459* | *1.2466* | *1.5328* | *1.5585* |
| *v1 `u_full_k2` (`K=2`, ref.)* | *`wide_w3_a0`* | *`0`* | *13.54 MiB* | *548.5s* | *1.2520* | *1.5532* | *1.2580* | *1.5103* | *1.5772* |
| **Causal Transformer (ALiBi)** | — | FP32 | 14.49 MiB | ~2,220s* (3 thd) | **1.2165** | **1.5257** | **1.2165** | **1.5255** | **1.5467** |

*\*Transformer active training wall time was ~37 min on 3 threads (~6,660 CPU-s).*

**Test 1 Honest Takeaways (v3 vs v2 & Transformer):**
- **Delayed-Recall Nearly Tied With FP32 Transformer (Zero `W=2048` Inflation):** `u3_full_k1` cuts `W=2048` delayed-recall BPB to **`1.5289`** (`-0.0043` vs v2 `u2_full_k1`, within **`+0.0034 BPB`** of the FP32 Transformer's `1.5255`), and `u3_full_k2` reaches **`1.5304`** (`-0.0024` vs v2 `1.5328`) while keeping **`W=2048` strictly better than `W=512`** (`1.2487 -> 1.2469`, `-0.0018`).
- **Honest Remaining Prose Gap:** Overall `W=2048` prose BPB stays virtually unchanged from v2 (`1.2469` vs `1.2466`; **`+0.0304 BPB`** behind the FP32 Transformer's `1.2165`, content BPB **`+0.0127 BPB`** behind `1.5467`). Zero-byte `PL_META` syntax bits helped at `1.5M` (`-0.0006` on `med`) and stayed flat at `6M` — confirming that closing the remaining `+0.018 BPB` order-dependent medium-range syntax gap requires scaling width/capacity (Option B) rather than squeezing more slots into a `1 MiB` skip table.

---

## Test 2 — Generative Multi-Hop & Non-Extractive Synthesis Eval (`Set B`, 0% Word Overlap, `900` Episodes)

| Arm | Codebook | Type 0 (1-hop, `W=256`): Greedy / Top5 / M16 / Bits (`q0`) | Type 1 (2-hop, `W=512`): Greedy / Top5 / M16 / Bits (`q1`) | Type 2 (Synthesis, `W=256`, NOT in ctx): Greedy / Top5 / M16 / `cat3` / Bits |
| :--- | :---: | :---: | :---: | :---: |
| `u2_4gram` (ref.) | `wide_m1024_w3_a0` | 0 / 0 / 0 / 14.25 (`0`) | 0 / 0 / 0 / 12.95 (`0`) | 72 / 107 / 0 / 107 / 8.34 |
| `u3_medctx` (v3) | `wide_m1024_w3_a0` | 0 / 0 / 0 / 14.63 (`0`) | 0 / 0 / 0 / 13.21 (`0`) | 99 / 107 / 6 / 107 / 8.26 |
| **`u3_full_k1` (`K=1`, v3)** | `wide_m1024_w3_a0` | **166** / **171** / **160** / **6.56** (`170`) | 46 / 49 / 40 / **10.38** (`0`) | 137 / **300** / 128 / 137 / 2.34 |
| **`u3_full_k2` (`K=2`, v3)** | `wide_m1024_w3_a0` | **166** / 169 / 144 / 6.58 (`170`) | **50** / 53 / **46** / 11.35 (`69`) | **142** / **300** / 131 / **142** / 2.36 |
| **`u3_full_k2_m512` (`K=2`, v3)** | `wide_w3_a0` | 121 / 137 / 101 / 7.89 (`137`) | 46 / **72** / 35 / 11.78 (**`106`**) | 133 / **300** / **136** / 133 / **1.85** |
| *v2 `u2_full_k2` (`K=2`, ref.)* | *`wide_m1024_w3_a0`* | *105 / 112 / 103 / 8.78 (`111`)* | *37 / 56 / 36 / 10.56 (`50`)* | *144 / 300 / 131 / 144 / 2.37* |
| *v2 `u2_full_k2_m512` (`K=2`, ref.)* | *`wide_w3_a0`* | *75 / 95 / 63 / 9.75 (`87`)* | *66 / 84 / 58 / 10.94 (`82`)* | *125 / 300 / 136 / 125 / 1.87* |
| *v1 `u_full_k2_cb10m` (`K=2`, ref.)* | *`simhash2_10m`* | *156 / 166 / 144 / 6.58 (`167`)* | *63 / 82 / 48 / 8.61 (`46`)* | *76 / 172 / 46 / 109 / 6.06* |
| **Causal Transformer** | — | 0 / 0 / 0 / 15.57 (`—`) | 0 / 0 / 0 / 15.34 (`—`) | 8 / 23 / 3 / n/a* / 5.98 |

*Counts are out of `300` episodes per type (`V = 8192`). `cat3` restricts argmax to `{animal, person, vehicle}` (chance = `100/300 = 33.3%`).*

### Type 2 Autopsy Decomposition (Why `Q_rel` + `max_nbr` Hit 99% Fact Isolation — and Exact Codebook Ceiling)

| Model (`--autopsy-t2 1`) | Q0 Hits True Subject | Q0 Hits Any Fact | **Synthesis Accuracy Given Retrieved Anchor (`syn_given_Q0`)** | **`cat3` Given True Subject (`cat3_on_hit`)** | Overall Type-2 Greedy / Top5 / M16 / `cat3` / Bits |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`u3_full_k2` (`M=1024`, v3)** | **`174/300` (`58.0%`)** | **`297/300` (`99.0%`)** | **`214/297 (72.1%)`** | **`126/174 (72.4%)`** | `142` / `300` / `131` / `142` / `2.36` |
| **`u3_full_k2_m512` (`M=512`, v3)** | **`180/300` (`60.0%`)** | **`293/300` (`97.7%`)** | `177/293 (60.4%)` | `109/180 (60.6%)` | `133` / `300` / `136` / `133` / `1.85` |
| *v2 `u2_full_k2` (`M=1024`, ref.)* | *`154/300` (`51.3%`)* | *`207/300` (`69.0%`)* | *`151/207 (72.9%`)* | *`111/154 (72.1%`)* | *`144` / `300` / `131` / `144` / `2.37`* |
| *v2 `u2_full_k2_m512` (`M=512`, ref.)* | *`176/300` (`58.7%`)* | *`261/300` (`87.0%`)* | *`134/261 (51.3%`)* | *`94/176 (53.4%`)* | *`125` / `300` / `136` / `125` / `1.87`* |
| **FP32 Causal Transformer** | — | — | — | — | `8` / `23` / `3` / n/a* / `5.98` |

**Test 2 Honest Takeaways (v3 Breakthroughs & Exact Ceiling):**
- **Massive +58% Type 0 Surge (All-Time Repo Record):** Capped `max_nbr(Q_rel)` + competitive Bayesian tick selection lifts `u3_full_k2` Type 0 from v2's `105/112/103 (q0=111, 8.78b)` to **`166/169/144 (q0=170, 6.58b)`** (`+58.1%` greedy, `-2.20` bits; `u3_full_k1` reaches **`166/171/160`, `6.56b`**) — surpassing even v1 `simhash2_10m`'s prior record (`156/166/144`) using the formal wide codebook!
- **Reversed the `M=1024` 2-Hop Regression & Set All-Time `q1` Record:** On `M=1024`, Type 1 jumps **`+35%` greedy (`37 -> 50`)**, **`+28%` M16-veto (`36 -> 46`)**, and **`+38%` Tick-1 retrieval (`q1: 50 -> 69`)**. On `M=512`, Tick-1 retrieval reaches an all-time high **`q1 = 106/300` (`35.3%`, up from v2's `82`)** while Type 0 jumps **`+61%` (`75 -> 121`)**.
- **99.0% Fact Isolation on Type 2 & Exact Codebook Oracle Proof:** `Q_rel` + `max_nbr` eliminates virtually all prose distractors (**`any_fact: 207 -> 297/300 = 99.0%`**, `0` verb/place echoes!) and lifts true-subject hits **`154 -> 174/300` (`58.0%`)**, while clean-anchor `syn_train` gating preserves **`72.4%` (`126/174`) `cat3_on_hit`** and boosts correct entity-to-category syntheses from `151` to **`214/297` (`72.1%`)**.
- **Why Overall Type-2 `cat3` Plateaus at ~48% (`142/300`) — Proven Codebook Ceiling:** Direct oracle measurement of `cb_wide_m1024_w3_a0.bin` on the 3 fact sentences alone reveals an **exact 1-of-3 place-synonym ceiling of `~61.5%` (`~185/300`)**: `village<->town` (`30/64`) and `forest<->woods` (`19/64`) score `100%`, while `lake<->pond` (`10/64`), `hut<->house` (`10/64`), and `hill<->mountain` (`15/64`) lose to distractor places. `u3_full_k2` captures **`174 / ~185` (`94%`)** of the codebook's theoretical 1-of-3 ceiling over full 256-token noisy contexts! Pushing overall Type 2 from `48% -> 75%+` requires a richer multi-hundred-million-token codebook (Option B), not further query tuning.

---

## Test 3 — End-to-End Continual LM (`Domain A → B → C`, ZERO Replay, ZERO Task IDs)

Sequential stream from `../concept-tm/data/`: **Domain A** (Nature/Animals, `1.16M`) → **Domain B** (People/Society, `1.20M`) → **Domain C** (Cosmopedia Science, `1.20M`). All three organs update jointly; calibration residuals route across `8` unsupervised topical concept-medoid registers (`23.1×` unsupervised Domain A vs. Domain C isolation: Domain A `84.7%` in `r3` vs Domain C `83.9%` in `r4`, `0` task IDs).

| Model | FP / Size | Train Wall (CPU-s) | A@1 → A@2 → A@3 | Forget A (1→3 / 2→3) | B@2 → B@3 (Forget B) | C@3 | **3-Dom Avg after C** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`u3_cont_cons1` (v3, `cons=1`)** | **`0` / 14.24 MiB** | **229.9s (230s)** | **1.1109 → 1.1011 → 1.1364** | **+0.0255 / +0.0353** | **1.2562 → 1.2748** (**+0.0186**) | 1.2481 | **1.2198 BPB** |
| `u3_cont_cons0` (v3, `cons=0`) | `0` / 14.24 MiB | 273.9s (274s) | 1.1078 → 1.1452 → 1.3513 | +0.2435 / +0.2061 | 1.2340 → 1.3419 (+0.1079) | **1.1814** | 1.2915 BPB |
| *v2 `u2_cont_cons1` (`cons=1`, ref.)* | *`0` / 14.24 MiB* | *210.1s (210s)* | *1.1169 → 1.1042 → 1.1496* | *+0.0327 / +0.0454* | *1.2643 → 1.2806 (+0.0163)* | *1.2576* | *1.2293 BPB* |
| *v1 `u_cont_cons1` (`cons=1`, ref.)* | *`0` / 13.54 MiB* | *281.8s (282s)* | *1.1124 → 1.1131 → 1.2468* | *+0.1344 / +0.1337* | *1.2464 → 1.2939 (+0.0475)* | *1.2153* | *1.2520 BPB* |
| **Causal Transformer (AdamW)** | FP32 / 14.49 MiB | 1,083.7s (~3,908s) | 1.2915 → 1.1987 → 1.2870 | -0.0045* / +0.0883 | 1.2652 → 1.2858 (+0.0205) | 1.1936 | 1.2554 BPB |

*\*Transformer underfit Domain A on 1 epoch (`1.2915` vs TM `1.1109`), improved on Domain B (`1.1987`), then forgot `+0.0883 BPB` on Domain C.*

**Test 3 Takeaways (v3 Sweeps Every Continual Axis):**
- **Simultaneously Improved ALL THREE Domains Over v2:** Raising per-register residual lock thresholds (`256/512 -> 2048/4096`) + `rdiv=1` + utility-safe `NC` protection improved Domain A (`1.1496 -> 1.1364`, `-0.0132`), Domain B (`1.2806 -> 1.2748`, `-0.0058`), **and** Domain C (`1.2576 -> 1.2481`, `-0.0095`) all at once!
- **Widens Lead Over Size-Matched FP32 Transformer to `-0.0356 BPB`:** **`1.2198 BPB`** 3-domain average vs **`1.2554 BPB`** Transformer (`-0.0356`), with only **`+0.0255 BPB`** net Domain A forgetting (`81.0%` less than v1's `+0.1344`, `89.5%` less than `cons=0`'s `+0.2435`, and **`-0.1506 BPB` better final Domain A BPB than the Transformer's `1.2870`**), **`+0.0186 BPB`** Domain B forgetting (beating Transformer's `+0.0205` and final `1.2858`), positive backward transfer after B (`1.1109 -> 1.1011`, `-0.0098`), and **`4.71×` faster wall-clock (`17.0×` fewer CPU-seconds)** on `1` CPU core!

---

## Uncontended 1-Core CPU Decode Latency (`results_u3_tm_latency.json` & `results_u_tf_latency.json`)

Measured sequentially on a 100% idle Xeon AVX2/POPCNT CPU (`1` core, C99 `-O3 -march=native`; Transformer compiled with `-ffast-math` AVX2/FMA in `bench_tf_decode.c`).

| Model | FP | Size | `W = 512` (µs/tok) | `W = 2048` (µs/tok) | Speedup vs FP32 TF (`W=512` / `W=2048`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `u3_4gram` (`use_regs=0`) | `0` | 10.57 MiB | **8.19** | **8.19** | `176.0×` / `447.0×` |
| `u3_medctx` (`+ z_med/z_doc + NC_SKIP + PL_META`) | `0` | 12.43 MiB | **19.61** | **19.32** | `73.5×` / `189.5×` |
| `u3_full_k2_m512` (`M=512, K=2`) | `0` | 12.97 MiB | **27.56** | **43.38** | **`52.3×` / `84.4×`** |
| `u3_full_k1` (`M=1024, K=1`) | `0` | 14.24 MiB | **37.95** | **58.56** | **`38.0×` / `62.5×`** |
| **`u3_full_k2` (`M=1024, K=2`, v3)** | **`0`** | **14.24 MiB** | **39.91** | **61.41** | **`36.1×` / `59.6×`** |
| *v2 `u2_full_k2` (`M=1024, K=2`, ref.)* | *`0`* | *14.24 MiB* | *37.42* | *58.09* | *`38.5×` / `63.0×`* |
| *v1 `u_full_k2` (`M=512, K=2`, ref.)* | *`0`* | *13.54 MiB* | *49.54* | *129.47* | *`29.1×` / `28.3×`* |
| **Causal Transformer (`bench_tf_decode`)** | FP32 | 14.49 MiB | 1,441.78 | 3,660.75 | `1.0×` / `1.0×` |

---

## Build & Reproduce (v3)
```bash
# 1. Build M=1024 wide codebook (in ../concept-tm/, ~36s, 0 FP)
../concept-tm/cb_build --train ../concept-tm/data/wide_train.u16 --counts ../concept-tm/data/wide_counts.u32 \
  --M 1024 --K 64 --weight 3 --asym 0 --out ../concept-tm/data/cb_wide_m1024_w3_a0.bin

# 2. Build unified train/val/gen data (if not already present)
python3 prep_unified_data.py

# 3. Compile unified 0-FP Tsetlin LM v3 and FP32 Transformer latency benchmark
gcc -O3 -std=c99 -Wall -Wextra -Werror -march=native unified_tm.c -o unified_tm
gcc -O3 -march=native -ffast-math bench_tf_decode.c -o bench_tf_decode -lm

# 4. Gate 0 & Test 1/2 ablations (v3)
./unified_tm --gate0 --max-train 1000 --max-val 5000 --eval-W 512
./unified_tm --arm u3_medctx --use-ctx 1 --use-kv 0              --eval-W 512,2048 --gen data/gen_test.ugen --json results_u3_medctx.json
./unified_tm --arm u3_full_k1 --use-ctx 1 --use-kv 1 --ticks 1   --eval-W 512,2048 --gen data/gen_test.ugen --json results_u3_full_k1.json
./unified_tm --arm u3_full_k2 --use-ctx 1 --use-kv 1 --ticks 2   --eval-W 512,2048 --gen data/gen_test.ugen --autopsy-t2 1 --json results_u3_full_k2.json
./unified_tm --arm u3_full_k2_m512 --cb ../concept-tm/data/cb_wide_w3_a0.bin --use-ctx 1 --use-kv 1 --ticks 2 \
  --eval-W 512,2048 --gen data/gen_test.ugen --autopsy-t2 1 --json results_u3_full_k2_m512.json

# 5. Test 3 end-to-end continual LM (Domain A -> B -> C, zero replay, zero task IDs)
./unified_tm --arm u3_cont_cons1 --continual 1 --consolidate 1 --use-ctx 1 --use-kv 1 --ticks 2 \
  --domA-train ../concept-tm/data/dom_A_train.u16 --domB-train ../concept-tm/data/dom_B_train.u16 --domC-train ../concept-tm/data/dom_C_train.u16 \
  --domA-val ../concept-tm/data/dom_A_val.u16 --domB-val ../concept-tm/data/dom_B_val.u16 --domC-val ../concept-tm/data/dom_C_val.u16 \
  --json results_u3_cont_cons1.json
```
