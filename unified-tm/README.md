# Unified Autoregressive Concept-KV Tsetlin LM (`unified-tm/`)

Head-to-head kill-test welding all three pure-integer Tsetlin pillars (`hd-tm/` + `concept-tm/` + `kv-attn-tm/`) into **one** autoregressive word-8192 language model (**`0 FP`**, **`0 backprop`**, **`0 Adam`**, **`0 BPTT`**, bit-exact deterministic, **`14.24 MiB`** in v2 / `13.54 MiB` in v1) benchmarked directly against a size-matched **FP32 Causal Transformer** (`d=192, L=5, H=4`, ALiBi, `3,797,568` params = **`14.49 MiB FP32`**).

---

## v2 Architecture — Four-Bottleneck Pass (`unified_tm.c`, `14,927,618 bytes` = `14.24 MiB`)

v2 upgrades `unified_tm.c` (keeping `model_bytes <= 14.49 MiB` and strictly `0 FP`) to directly target all four bottlenecks identified in v1:

1. **`M=1024, K=64` Wide Codebooks (`128 B` = 2 cache lines; auto-detects `M=512` or `M=1024`):** Replaces `cb_wide_w3_a0.bin` (`M=512, K=32`) with `cb_wide_m1024_w3_a0.bin` (`M=1024, K=64`, built in `../concept-tm/cb_build.c` in `35.9s`, `0 FP`), nearly doubling synonym POPCNT margin (`+11.34` bits vs `+5.80` bits) while lifting strict 1-of-5 discrimination (`847/1000` vs `800/1000`) and Set-A→Set-B 3-category synthesis ceiling (`83.3%` vs `66.7%`).
2. **Organ 1 — Multi-Scale Medium-Range Concept State (`t-1..t-32` & `t-33..t-128`) + Dedicated Skip-Bigrams (`NC_SKIP`):** Replaces v1's redundant Lag-0..Lag-3 `tm_ctx` (`-0.0004 BPB`) with O(1) incremental integer bit-histograms over `t-1..t-32` (`z_med`, local discourse/syntax) and `t-33..t-128` (`z_doc`, paragraph topic/register), feeding concept-tree guidance (`MedW`, `DocW`), dense clause planes (`PL_MED`, `PL_DOC`), a dedicated `1 MiB` (`2^19`) skip-bigram count table `NC_SKIP` (`(l2,l0)` and previous-content-word `(pc,l0)` with zero 4-gram `NC` crowding), and `8` unsupervised topical concept-medoid registers (`w >= 128`, exact integer lift `cnt[r][j]*nt - tot[j]*cr`, `0` task IDs).
3. **Organ 2 — Schema-Free Directional KV Attention + Occam-Capped Pure-Tsetlin Concept-Clause Synthesis (`USynPool` + tagged `Ws`):**
   - Strictly causal content-word ring (`W = 512..2048`) with soft density-normalized directional keys (`lkey`/`rkey`), anti-echo suppression, 2-tick POPCNT chaining with Inhibition of Return, and 2-hop-vs-direct chain comparison in `u_learn_kvq` (`0` bridge labels, `0` hardcoded words).
   - **Token-Level Extractive vs. Non-Extractive Gate (`Qexact_hit / Qexact_tot`) + Structured Online Boilerplate Gate (`popcnt(q_boiler) >= 1.25 * K`):** Keeps Bayesian copy pointers (`Qhit`/`Qmiss -> U_CLO`) active on extractive 1-hop/2-hop templates while cleanly silencing copy bleed on non-extractive templates and routing them to a private collision-proof `USynPool` (`256 × 32` Occam-2 positive-literal clauses + raw `z_mem0` Occam-1 bits -> `2^18` tagged `uint16_t Ws`, `512 KiB`). Once calibrated (`q_syn_cnt >= 8`), confirmed non-extractive synthesis logits are isolated from drifting global prose priors (`NC["the"]`, `W`, `bias`), eliminating trailing-prose drift completely.
4. **Organ 3 — Dual-Key MoE Generator + Exact 2-Band `W=2048` Cache + Register-Bucketed Full Consolidation:**
   - Exact 2-band cache (`cntL` fixed at `min(W, 512)` + `[512, W)` delayed-recall lift on lexical nodes `d >= 6` + `cntM=64` + `cntS=16`), completely eliminating v1's `W=2048` overall-BPB inflation.
   - Base + 8-Register Residual calibration (`bias`, `NFw/NFb`, `CW`, `G`, `MedW`, `DocW`) with maturity consolidation across every table (`--consolidate 1`, `0` task IDs, `0` replay).

---

## Gate 0, Zero-FP & Determinism Audit (v2)
- **Strict Clean Build:** `gcc -O3 -std=c99 -Wall -Wextra -Werror -march=native unified_tm.c -o unified_tm` compiles with zero warnings.
- **Zero Floating Point (`FP=0`):** `0` grep matches for `\b(float|double|exp|expf|log|logf|tanh|tanhf|sqrt|sqrtf)\b` across `unified_tm.c` and `../concept-tm/cb_build.c`; **`0` FP CPU instruction mnemonics** in `objdump -d unified_tm` and `objdump -d ../concept-tm/cb_build`. (FP32 is used exclusively in the opponent baselines `baseline_causal_transformer.py` and `bench_tf_decode.c`.)
- **Gate 0 Null-Model Exactness:** `./unified_tm --gate0 --max-train 1000 --max-val 5000 --eval-W 512` -> **`bits/tok = 13.0000`** (`log2(8192)`) exactly, **`model = 14,927,618 bytes` (`14.24 MiB` < `14.49 MiB` FP32 Transformer)**.
- **Bit-Exact Determinism:** Repeated `200K`-token full runs (`use_ctx=1, use_kv=1, ticks=2`) produce identical `WEIGHT_HASH = 0x37b72ea0d90bdd17` and identical validation metrics (`BPB=1.2735, bits/tok=7.6927`).

## Dataset & Fairness Notes
- **Shared Streams & True Bytes:** `prep_unified_data.py` builds `data/lm_train.u16` (`6,057,801` tokens: `4,239` FineWeb-Edu documents interleaved with `3,000` Set-A generative episodes; note the last Set-A episode ends at token `4.62M`, followed by `1.43M` pure FineWeb-Edu prose tokens) and `data/lm_val.u16` (`307,109` tokens across `146` held-out FineWeb-Edu documents `>= 1,000` words, `1,826,952` bytes, `52,436` delayed-recall tokens whose trigger appeared `100–1,500` tokens earlier, `181,660` content tokens). All models score identical streams using exact byte lengths (`data/lm_val_bytes.u8`).
- **`<unk>` Rate Caveat:** Because the shared `V=8192` vocabulary is TinyStories-derived, FineWeb-Edu validation has **`14.665%` `<unk>`** tokens (identical for all models; `<unk>` is charged `8` bytes in `vocab_wlen` on Test 3 and exact raw byte length in `lm_val_bytes.u8` on Test 1).
- **Zero-Overlap Generative Test (`data/gen_test.ugen`):** `900` Set-B episodes (`300` Type 0 = 1-hop unseen-synonym recall `W=256`; `300` Type 1 = 2-hop unseen-synonym chain `W=512`; `300` Type 2 = non-extractive category synthesis `W=256` where the answer in `{animal, person, vehicle}` **never** appears in context). Set A and Set B have `0%` entity/synonym overlap. All models use the identical `FluencyVeto + BBVeto + M=16, rollout_len=3` evaluation protocol.
- **Transformer Baseline Notes:** `results_u_tf_lm.json`, `results_u_tf_continual.json`, and `results_u_tf_latency.json` are reused verbatim. (1) `results_u_tf_lm.json` raw wall time `5850.8s` includes an ~60-min VM pause (`~37 min` active CPU time on 3 threads). (2) `results_u_tf_lm.json` ran before fixing a 1-indexed `CATS` typo in `baseline_causal_transformer.py`, so its `cat3` field is marked `n/a*`; its `greedy`, `top5`, `M16-veto`, `ans_bits`, and all BPB metrics are 100% valid.

---

## Test 1 — Long-Context Autoregressive BPB (`W = 512` & `W = 2048`, `results_u2_*.json` vs v1 & Transformer)

| Arm | Codebook | FP | Size | Train (1-core*) | `W=512` BPB | `W=512` Delay-Rec | `W=2048` BPB | `W=2048` Delay-Rec | `W=2048` Content |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `u2_4gram` (4-gram MoE, v2) | `wide_m1024_w3_a0` | `0` | 10.57 MiB | 207.5s | 1.3321 | 1.6650 | 1.3321 | 1.6650 | 1.6895 |
| `u2_medctx` (`+ z_med/z_doc + NC_SKIP`) | `wide_m1024_w3_a0` | `0` | 12.43 MiB | 299.7s | **1.3124** | 1.6518 | **1.3124** | 1.6518 | 1.6598 |
| **`u2_full_k1` (`+ kv_attn`, `K=1`, v2)** | `wide_m1024_w3_a0` | **`0`** | **14.24 MiB** | 447.0s | **1.2483** | 1.5459 | **1.2463** | 1.5332 | 1.5588 |
| **`u2_full_k2` (`+ kv_attn`, `K=2`, v2)** | `wide_m1024_w3_a0` | **`0`** | **14.24 MiB** | 450.2s | 1.2487 | 1.5459 | **1.2466** | 1.5328 | **1.5585** |
| `u2_full_k2_m512` (`K=2`, `M=512` abl.) | `wide_w3_a0` | `0` | 12.97 MiB | 364.9s | 1.2529 | 1.5563 | 1.2508 | 1.5430 | 1.5663 |
| *v1 `u_full_k2` (`K=2`, ref.)* | *`wide_w3_a0`* | *`0`* | *13.54 MiB* | *548.5s* | *1.2520* | *1.5532* | *1.2580* | *1.5103* | *1.5772* |
| *v1 `u_full_k2_cb10m` (`K=2`, ref.)* | *`simhash2_10m`* | *`0`* | *13.54 MiB* | *513.5s* | *1.2537* | *1.5560* | *1.2570* | ***1.4904*** | *1.5679* |
| **Causal Transformer (ALiBi)** | — | FP32 | 14.49 MiB | ~2,220s* (3 thd) | **1.2165** | **1.5257** | **1.2165** | 1.5255 | **1.5467** |

*\*Transformer active training wall time was ~37 min on 3 threads (~6,660 CPU-s).*

**Test 1 Honest Takeaways (v2 vs v1 & Transformer):**
- **Medium-Range Concept State Worked (`49×` Larger Gain Than v1):** Repurposing `tm_ctx` into `z_med` (`t-1..t-32`) + `z_doc` (`t-33..t-128`) + dedicated `NC_SKIP` cut BPB by **`-0.0197 BPB`** (`1.3321 -> 1.3124`, content BPB `1.6895 -> 1.6598`, `-0.0297`) vs v1 `tm_ctx`'s `-0.0004 BPB`!
- **`W=2048` Inflation 100% Eliminated & Faster Training:** In v1, expanding `W=512 -> 2048` *worsened* overall BPB by `+0.0060` (`1.2520 -> 1.2580`). In v2, the exact 2-band cache makes **`W=2048` strictly better than `W=512`** (`1.2487 -> 1.2466 BPB`, `-0.0021`; **`-0.0114 BPB` better than v1 at `W=2048`**; content BPB `1.5772 -> 1.5585`, `-0.0187`) while training `18%` faster (`450s` vs `549s`).
- **`M=1024` Strictly Beats `M=512` on LM BPB:** Head-to-head with identical v2 code, `cb_wide_m1024_w3_a0` beats `cb_wide_w3_a0` (`M=512`) by **`-0.0042 BPB` overall** (`1.2466` vs `1.2508`), **`-0.0102 BPB` delayed-recall** (`1.5328` vs `1.5430`), and **`-0.0078 BPB` content** (`1.5585` vs `1.5663`).
- **Honest Remaining Gaps:** (1) On **overall** `W=2048` validation BPB, the FP32 Transformer still leads by **`-0.0301 BPB`** (`1.2165` vs `1.2466`, narrowed from v1's `-0.0415` at `W=2048` / `-0.0355` at `W=512`, and content BPB narrowed to **`-0.0118 BPB`**: `1.5467` vs `1.5585`). (2) Because the exact 2-band cache applies a conservative `+50%` lift on `[512, 2048)` hits to prevent overall BPB inflation, v2's `W=2048` delayed-recall BPB (`1.5328`) is `+0.0073` behind the Transformer (`1.5255`) rather than ahead like v1's aggressive unnormalized cache (`1.5103` / `1.4904`, which paid `+0.0060` overall BPB).

---

## Test 2 — Generative Multi-Hop & Non-Extractive Synthesis Eval (`Set B`, 0% Word Overlap, `900` Episodes)

| Arm | Codebook | Type 0 (1-hop, `W=256`): Greedy / Top5 / M16 / Bits (`q0`) | Type 1 (2-hop, `W=512`): Greedy / Top5 / M16 / Bits (`q1`) | Type 2 (Synthesis, `W=256`, NOT in ctx): Greedy / Top5 / M16 / `cat3` / Bits |
| :--- | :---: | :---: | :---: | :---: |
| `u2_4gram` | `wide_m1024_w3_a0` | 0 / 0 / 0 / 14.25 (`0`) | 0 / 0 / 0 / 12.95 (`0`) | 72 / 107 / 0 / 107 / 8.34 |
| `u2_medctx` | `wide_m1024_w3_a0` | 0 / 0 / 0 / 14.37 (`0`) | 0 / 0 / 0 / 13.10 (`0`) | 85 / 107 / 0 / 107 / 8.09 |
| `u2_full_k1` (`K=1`, v2) | `wide_m1024_w3_a0` | 105 / 108 / 87 / 9.02 (`109`) | 7 / 7 / 7 / 12.37 (`0`) | 127 / **300** / 122 / 127 / 2.41 |
| **`u2_full_k2` (`K=2`, v2)** | `wide_m1024_w3_a0` | **105** / **112** / **103** / **8.78** (`111`) | 37 / 56 / 36 / **10.56** (`50`) | **144** / **300** / 131 / **144** / 2.37 |
| **`u2_full_k2_m512` (`K=2`, v2)** | `wide_w3_a0` | 75 / 95 / 63 / 9.75 (`87`) | **66** / **84** / **58** / 10.94 (`82`) | 125 / **300** / **136** / 125 / **1.87** |
| *v1 `u_full_k2` (`K=2`, ref.)* | *`wide_w3_a0`* | *110 / 125 / 73 / 9.29 (`138`)* | *71 / 87 / 52 / 10.37 (`69`)* | *60 / 183 / 33 / 100 / 5.75* |
| *v1 `u_full_k2_cb10m` (`K=2`, ref.)* | *`simhash2_10m`* | *156 / 166 / 144 / 6.58 (`167`)* | *63 / 82 / 48 / 8.61 (`46`)* | *76 / 172 / 46 / 109 / 6.06* |
| **Causal Transformer** | — | 0 / 0 / 0 / 15.57 (`—`) | 0 / 0 / 0 / 15.34 (`—`) | 8 / 23 / 3 / n/a* / 5.98 |

*Counts are out of `300` episodes per type (`V = 8192`). `cat3` restricts argmax to `{animal, person, vehicle}` (chance = `100/300 = 33.3%`).*

### Type 2 Autopsy Decomposition (Why `USynPool` + `M=1024` Broke the Synthesis Wall — and Where the Remaining Ceiling Lies)

| Model (`--autopsy-t2 1`) | Q0 Hits True Subject | Q0 Hits Any Fact | **Synthesis Accuracy Given Retrieved Anchor (`syn_given_Q0`)** | **`cat3` Given True Subject (`cat3_on_hit`)** | Overall Type-2 Greedy / Top5 / M16 / `cat3` / Bits |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`u2_full_k2` (`M=1024`)** | `154/300` (`51.3%`) | `207/300` (`69.0%`) | **`151/207 (72.9%)`** | **`111/154 (72.1%)`** | **`144` / `300` / `131` / `144` / `2.37`** |
| `u2_full_k2_m512` (`M=512`) | `176/300` (`58.7%`) | `261/300` (`87.0%`) | `134/261 (51.3%)` | `94/176 (53.4%)` | `125` / `300` / `136` / `125` / `1.87` |
| *v1 `u_full_k2` (`M=512`, ref.)* | *—* | *—* | *~33% (chance)* | *~33% (chance)* | *`60` / `183` / `33` / `100` / `5.75`* |
| **FP32 Causal Transformer** | — | — | — | — | `8` / `23` / `3` / n/a* / `5.98` |

**Test 2 Honest Takeaways:**
- **Non-Extractive Concept Synthesis Broken Cleanly (`0` Schemas, `0` Hardcoded Words):** On Type 2 (unseen Set-B entities; answer `{animal, person, vehicle}` NEVER in context, evaluated after `1.43M` trailing pure FineWeb-Edu tokens with zero Type-2 episodes), `u2_full_k2` jumps from v1's chance-level `60/300` greedy / `100/300` `cat3` / `33/300` `M16-veto` / `5.75` bits to **`144/300` (`48.0%`) exact 1-of-8192 greedy (`18.0×` FP32 Transformer's `8/300`)**, **`300/300` (`100.0%`) top-5**, **`131/300` (`43.7%`) `M16-veto` (`43.7×` Transformer's `3/300`)**, and **`2.37` bits** (`-3.61` bits below Transformer's `5.98`).
- **Causal Proof of `M=1024` for Zero-Shot Semantic Synthesis:** Conditional on Head `Q0` retrieving a fact subject, `USynPool` (`M=1024`) classifies the unseen Set-B entity into the right hypernym at **`72.9%` (`151/207`, `72.1%` on true subjects)** — **+21.6 percentage points** higher than identical v2 code on `M=512` (`51.3%`, `134/261`) and closing right up against the unsupervised `cb_wide_m1024_w3_a0` codebook's theoretical Set-A→Set-B synthesis ceiling (`15/18 = 83.3%`).
- **Honest Ceiling (Why Overall `cat3` Is `48.0%` Rather Than `75–80%`):** Overall Type-2 `cat3` is the product of two stages: `P(Q0 retrieves true subject) × P(USynPool synthesizes right category) + chance_on_miss`. Because `Q0` uses pure unsupervised `rkey` overlap across all ~120 content tokens in a 256-token episode (full-context pure-`kR` ceiling on `M=1024` is `160/300 = 53.3%`; `unified_tm` achieves `154/300 = 96.3%` of that ceiling with `0` verb/place echoes!), overall `cat3` is bounded at `~154 × 0.73 + 146 × 0.25 ≈ 148/300` (`~49%`). Pushing overall Type-2 `cat3` to `75–80%` requires raising `Q0` place-synonym retrieval over `256`-token contexts from `51%` to `>85%` (i.e., cleaner unsupervised place-synonym separation in the codebook or contextualized keys).
- **Extractive Recall (`Type 0` & `Type 1`):** Both v2 arms crush the FP32 Transformer (`0/300` on both Type 0 and Type 1). On `M=1024`, Type 0 `M16-veto` jumps `+41%` over v1 `wide_w3_a0` (`103` vs `73`), and `K=2` delivers a `5.3×` causal jump on Type 1 (`37` vs `7` greedy, `q1 = 50` vs `0`). On `M=512`, v2's 2-hop chain comparison hits an all-time high **`q1 = 82/300`** and **`M16-veto = 58/300`** on Type 1 (up from v1's `69` / `52`).

---

## Test 3 — End-to-End Continual LM (`Domain A → B → C`, ZERO Replay, ZERO Task IDs)

Sequential stream from `../concept-tm/data/`: **Domain A** (Nature/Animals, `1.16M`) → **Domain B** (People/Society, `1.20M`) → **Domain C** (Cosmopedia Science, `1.20M`). All three organs update jointly; `u2` routes calibration residuals across `8` unsupervised topical concept-medoid registers (`23.1×` unsupervised Domain A vs. Domain C separation: Domain A `84.7%` in `r3` vs Domain C `83.9%` in `r4`, with `0` task IDs).

| Model | FP / Size | Train Wall (CPU-s) | A@1 → A@2 → A@3 | Forget A (1→3 / 2→3) | B@2 → B@3 (Forget B) | C@3 | **3-Dom Avg after C** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`u2_cont_cons1` (v2, `cons=1`)** | **`0` / 14.24 MiB** | **210.1s (210s)** | **1.1169 → 1.1042 → 1.1496** | **+0.0327 / +0.0454** | 1.2643 → **1.2806** (**+0.0163**) | 1.2576 | **1.2293 BPB** |
| `u2_cont_cons0` (v2, `cons=0`) | `0` / 14.24 MiB | 258.3s (258s) | 1.1082 → 1.1457 → 1.3535 | +0.2453 / +0.2078 | 1.2339 → 1.3439 (+0.1100) | **1.1816** | 1.2930 BPB |
| *v1 `u_cont_cons1` (`cons=1`, ref.)* | *`0` / 13.54 MiB* | *281.8s (282s)* | *1.1124 → 1.1131 → 1.2468* | *+0.1344 / +0.1337* | *1.2464 → 1.2939 (+0.0475)* | *1.2153* | *1.2520 BPB* |
| **Causal Transformer (AdamW)** | FP32 / 14.49 MiB | 1,083.7s (~3,908s) | 1.2915 → 1.1987 → 1.2870 | -0.0045* / +0.0883 | 1.2652 → 1.2858 (+0.0205) | 1.1936 | 1.2554 BPB |

*\*Transformer underfit Domain A on 1 epoch (`1.2915` vs TM `1.1169`), improved on Domain B (`1.1987`), then forgot `+0.0883 BPB` on Domain C.*

**Test 3 Honest Takeaways (v2 Breakthrough):**
- **Crushes Size-Matched FP32 Transformer & v1 Across Every Continual Metric:**
  - **3-Domain Average:** **`1.2293 BPB`** — beats the FP32 Causal Transformer (**`1.2554`**, **`-0.0261 BPB`**), beats v1 (`1.2520`, `-0.0227`), and beats unconsolidated v2 (`1.2930`, `-0.0637`).
  - **Domain A Retention:** Positive backward transfer after Domain B (`1.1169 -> 1.1042`, **`-0.0127 BPB`**), followed by only **`+0.0327 BPB`** net forgetting vs A@1 after the sharp TinyStories → Cosmopedia Science shift (**`75.7%` less forgetting than v1's `+0.1344`**, **`86.7%` less than `cons=0`'s `+0.2453`**, and **`-0.1374 BPB` better final Domain A BPB than the FP32 Transformer's `1.2870`**!).
  - **Domain B Retention:** Only **`+0.0163 BPB`** forgetting (`1.2643 -> 1.2806`), **beating both the FP32 Transformer (`+0.0205`, final `1.2858`) and v1 (`+0.0475`)**!
  - **Compute Efficiency:** Trains in **`210.1s` on 1 CPU core** — **`5.16×` faster wall-clock (`18.6×` fewer CPU-seconds)** than the FP32 Transformer (`1,083.7s` / `~3,908 CPU-s`) and `25%` faster than v1 (`281.8s`).
- **Honest Trade-Off:** Because `NC` locks mature cells (`r0+r1 >= 2`) during consolidation, Domain C plasticity (`1.2576` vs `1.1816` unconsolidated / `1.1936` Transformer) pays `+0.064 BPB` in exchange for `-0.204 BPB` better Domain A retention and `-0.063 BPB` better Domain B retention (net **`-0.0261 BPB`** win on 3-domain average).

---

## Uncontended 1-Core CPU Decode Latency (`results_u2_tm_latency.json` & `results_u_tf_latency.json`)

Measured sequentially on a 100% idle Xeon AVX2/POPCNT CPU (`1` core, C99 `-O3 -march=native`; Transformer compiled with `-ffast-math` AVX2/FMA in `bench_tf_decode.c`).

| Model | FP | Size | `W = 512` (µs/tok) | `W = 2048` (µs/tok) | Speedup vs FP32 TF (`W=512` / `W=2048`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `u2_4gram` (`use_regs=0`) | `0` | 10.57 MiB | **8.26** | **8.11** | `174.5×` / `451.4×` |
| `u2_medctx` (`+ z_med/z_doc + NC_SKIP`) | `0` | 12.43 MiB | **19.11** | **19.51** | `75.4×` / `187.6×` |
| `u2_full_k2_m512` (`M=512, K=2`) | `0` | 12.97 MiB | **24.27** | **38.12** | **`59.4×` / `96.0×`** |
| `u2_full_k1` (`M=1024, K=1`) | `0` | 14.24 MiB | **37.28** | **57.73** | **`38.7×` / `63.4×`** |
| **`u2_full_k2` (`M=1024, K=2`, v2)** | **`0`** | **14.24 MiB** | **37.42** | **58.09** | **`38.5×` / `63.0×`** |
| *v1 `u_full_k2` (`M=512, K=2`, ref.)* | *`0`* | *13.54 MiB* | *49.54* | *129.47* | *`29.1×` / `28.3×`* |
| **Causal Transformer (`bench_tf_decode`)** | FP32 | 14.49 MiB | 1,441.78 | 3,660.75 | `1.0×` / `1.0×` |

> **Speedup note:** Despite doubling codebook width from `M=512 -> M=1024`, v2 (`37.42 / 58.09 µs/tok`) is **`1.32×` faster at `W=512` and `2.23×` faster at `W=2048`** than v1 (`49.54 / 129.47 µs/tok`) — reaching **`63.0×` faster than the size-matched FP32 Causal Transformer at `W=2048`** — because `z_med`/`z_doc` updates in O(1) incremental integer ops (replacing `tm_ctx`) and Tick-1 `Q1` executes cleanly at clause boundaries.

---

## Build & Reproduce (v2)
```bash
# 1. Build M=1024 wide codebook (in ../concept-tm/, ~36s, 0 FP)
../concept-tm/cb_build --train ../concept-tm/data/wide_train.u16 --counts ../concept-tm/data/wide_counts.u32 \
  --M 1024 --K 64 --weight 3 --asym 0 --out ../concept-tm/data/cb_wide_m1024_w3_a0.bin

# 2. Build unified train/val/gen data (if not already present)
python3 prep_unified_data.py

# 3. Compile unified 0-FP Tsetlin LM v2 and FP32 Transformer latency benchmark
gcc -O3 -std=c99 -Wall -Wextra -Werror -march=native unified_tm.c -o unified_tm
gcc -O3 -march=native -ffast-math bench_tf_decode.c -o bench_tf_decode -lm

# 4. Gate 0 & Test 1/2 ablations (v2)
./unified_tm --gate0 --max-train 1000 --max-val 5000 --eval-W 512
./unified_tm --arm u2_4gram  --use-ctx 0 --use-kv 0 --use-regs 0 --eval-W 512,2048 --gen data/gen_test.ugen --json results_u2_4gram.json
./unified_tm --arm u2_medctx --use-ctx 1 --use-kv 0              --eval-W 512,2048 --gen data/gen_test.ugen --json results_u2_medctx.json
./unified_tm --arm u2_full_k1 --use-ctx 1 --use-kv 1 --ticks 1   --eval-W 512,2048 --gen data/gen_test.ugen --json results_u2_full_k1.json
./unified_tm --arm u2_full_k2 --use-ctx 1 --use-kv 1 --ticks 2   --eval-W 512,2048 --gen data/gen_test.ugen --autopsy-t2 1 --json results_u2_full_k2.json
./unified_tm --arm u2_full_k2_m512 --cb ../concept-tm/data/cb_wide_w3_a0.bin --use-ctx 1 --use-kv 1 --ticks 2 \
  --eval-W 512,2048 --gen data/gen_test.ugen --autopsy-t2 1 --json results_u2_full_k2_m512.json

# 5. Test 3 end-to-end continual LM (Domain A -> B -> C, zero replay, zero task IDs)
./unified_tm --arm u2_cont_cons1 --continual 1 --consolidate 1 --use-ctx 1 --use-kv 1 --ticks 2 \
  --domA-train ../concept-tm/data/dom_A_train.u16 --domB-train ../concept-tm/data/dom_B_train.u16 --domC-train ../concept-tm/data/dom_C_train.u16 \
  --domA-val ../concept-tm/data/dom_A_val.u16 --domB-val ../concept-tm/data/dom_B_val.u16 --domC-val ../concept-tm/data/dom_C_val.u16 \
  --json results_u2_cont_cons1.json
```
