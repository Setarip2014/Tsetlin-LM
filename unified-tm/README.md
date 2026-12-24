# Unified Autoregressive Concept-KV Tsetlin LM (`unified-tm/`)

Head-to-head kill-test welding all three pure-integer Tsetlin pillars (`hd-tm/` + `concept-tm/` + `kv-attn-tm/`) into **one** autoregressive word-8192 language model (**`0 FP`**, **`0 backprop`**, **`0 Adam`**, **`0 BPTT`**, bit-exact deterministic, **`13.54 MiB`**) benchmarked directly against a size-matched **FP32 Causal Transformer** (`d=192, L=5, H=4`, ALiBi, `3,797,568` params = **`14.49 MiB FP32`**).

## Architecture (`unified_tm.c`, `14,201,612 bytes` = `13.54 MiB`)

1. **Organ 1 — Causal Contextual Concept State (`tm_ctx`, Wall 2.5):** Reused verbatim from `../concept-tm/concept_tm.c` (`ctx_B=16, ctx_C=128`, concept-routed, `0` trunk). Continuously predicts `z_ctx` (`32`-of-`512` concept bitboard of the next word) to guide the concept-sorted output tree (`U_NSIG` + `CtxW`), drive `Head V`, and populate dense plane `PL_CTX`.
2. **Organ 2 — Schema-Free Directional KV Attention (`kv_attn`, Wall 3 lineage, `W = 512..2048`):** Strictly causal content-word ring (`U_KVWIN=4`) storing directional left/right context keys (`lkey`/`rkey`, cached popcounts with soft density norm `denom = kpop > 96 ? kpop + 32 : 128`), predecessor IDs, and dual-window count-trees (`cntL`/`cntS`, giving both cache attention and `O(1)` in-window TF-IDF).
   - `Head L`: local semantic induction.
   - `Head V`: contextual concept pointer (`z_ctx` vs ring values).
   - `Head Q0 / Q1` (`--ticks 1..2`): `512` tagged opener buckets × `2` clauses × `2` ticks (`U_QB=512, U_QC=2`), online boilerplate tracker (`0` hardcoded words), contrastive hardest-negative `W_val` updates, margin-rule directional gains `(g_L, g_R, g_val)`, Inhibition of Return across ticks, backward POPCNT chaining (`0` bridge labels), and exact 5-bit Bayesian `(Qhit, Qmiss) -> U_CLO` copy pointers.
3. **Organ 3 — Dual-Key MoE Tsetlin Generator (`hd-tm` lineage):** Two routed clause tables (`B=64, C=64`, Occam-capped memory half `max_inc <= 2`, `1 MiB` hashed `int8` weight table `W`, space-saving 4-gram count-state table `NC` with PAQ context mixer `NFw/NFb`, fine Q4 logits, plus zero-RAM direct 32-bit raw `z_mem0` concept readout into `W` at sentence boundaries) over a 13-depth concept-sorted vocabulary tree. End-to-end maturity consolidation (`--consolidate 1`) protects all three organs jointly with zero task IDs and zero replay buffers.

## Gate 0, Zero-FP & Determinism Audit
- **Strict Clean Build:** `gcc -O3 -std=c99 -Wall -Wextra -Werror -march=native unified_tm.c -o unified_tm` compiles with zero warnings.
- **Zero Floating Point (`FP=0`):** `0` grep matches for `\b(float|double|exp|expf|log|logf|tanh|tanhf|sqrt|sqrtf)\b` across `unified_tm.c`, `../concept-tm/cb_build.c`, and `../concept-tm/concept_tm.c`; `0` FP CPU instruction mnemonics in `objdump -d unified_tm` and `objdump -d ../concept-tm/cb_build`. (FP32 is used exclusively in the opponent baselines `baseline_causal_transformer.py` and `bench_tf_decode.c`.)
- **Gate 0 Null-Model Exactness:** `./unified_tm --gate0 --max-val 1000` -> `bits/tok = 13.0000` (`log2(8192)`) exactly, `model = 14,201,612 bytes` (`13.54 MiB` < `14.49 MiB` FP32 Transformer).
- **Bit-Exact Determinism:** Repeated `200K`-token full runs (`use_ctx=1, use_kv=1, ticks=2`) produce identical `WEIGHT_HASH = 0x850fbeb488fd2a8c` and identical validation metrics.

## Dataset & Fairness Notes
- **Shared Streams & True Bytes:** `prep_unified_data.py` builds `data/lm_train.u16` (`6,057,801` tokens: `4,239` FineWeb-Edu documents interleaved with `3,000` Set-A generative episodes) and `data/lm_val.u16` (`307,109` tokens across `146` held-out FineWeb-Edu documents `>= 1,000` words, `1,826,952` bytes, `52,436` delayed-recall tokens whose trigger appeared `100–1,500` tokens earlier, `181,660` content tokens). Both models score identical streams using exact byte lengths (`data/lm_val_bytes.u8`).
- **`<unk>` Rate Caveat:** Because the shared `V=8192` vocabulary is TinyStories-derived, FineWeb-Edu validation has **`14.665%` `<unk>`** tokens (identical for both models; `<unk>` is charged `8` bytes in `vocab_wlen` on Test 3 and exact raw byte length in `lm_val_bytes.u8` on Test 1).
- **Zero-Overlap Generative Test (`data/gen_test.ugen`):** `900` Set-B episodes (`300` Type 0 = 1-hop unseen-synonym recall `W=256`; `300` Type 1 = 2-hop unseen-synonym chain `W=512`; `300` Type 2 = non-extractive category synthesis `W=256` where the answer in `{animal, person, vehicle}` **never** appears in context). Set A and Set B have `0%` entity/synonym overlap. Both models use the identical `FluencyVeto + BBVeto + M=16, rollout_len=3` evaluation protocol.
- **Baseline Measurement Notes:** (1) `results_u_tf_lm.json` reports `train_s = 5850.8s` wall time, which includes an ~60-minute VM pause during training (`~37 min` active CPU time on 3 threads). (2) `results_u_tf_lm.json` ran before fixing a 1-indexed `CATS` tuple typo in `baseline_causal_transformer.py`, so its recorded `cat3` field (`0/300`) is invalid and marked `n/a*` below; its `greedy`, `top5`, `M16-veto`, `ans_bits`, and all BPB metrics are unaffected and 100% valid.

---

## Test 1 — Long-Context Autoregressive BPB (`W = 512` & `W = 2048`, `results_u_*.json`)

| Arm | Codebook | FP | Size | Train CPU (1-core*) | `W=512` BPB | `W=512` Delay-Rec | `W=2048` BPB | `W=2048` Delay-Rec | `W=2048` Content |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `u_4gram` (4-gram MoE) | `wide_w3_a0` | `0` | 10.09 MiB | 215.6s | 1.3349 | 1.6732 | 1.3349 | 1.6732 | 1.6988 |
| `u_ctx` (`+ tm_ctx`) | `wide_w3_a0` | `0` | 12.41 MiB | 382.3s | 1.3345 | 1.6732 | 1.3345 | 1.6732 | 1.6985 |
| `u_full_k1` (`+ kv_attn`, `K=1`) | `wide_w3_a0` | `0` | 13.54 MiB | 467.7s | **1.2520** | 1.5557 | 1.2583 | 1.5140 | 1.5799 |
| **`u_full_k2` (`+ kv_attn`, `K=2`)** | `wide_w3_a0` | **`0`** | **13.54 MiB** | 548.5s | **1.2520** | **1.5532** | 1.2580 | **1.5103** | 1.5772 |
| **`u_full_k2_cb10m` (`K=2`)** | `simhash2_10m` | **`0`** | **13.54 MiB** | 513.5s | 1.2537 | 1.5560 | 1.2570 | **1.4904** | 1.5679 |
| **Causal Transformer (ALiBi)** | — | FP32 | 14.49 MiB | ~2,220s* (3 thd) | **1.2165** | **1.5257** | **1.2165** | 1.5255 | **1.5467** |

*\*Transformer active training wall time was ~37 min on 3 threads (~6,660 CPU-s); `results_u_tf_lm.json` raw wall timestamp is `5850.8s` due to VM pause.*

**Test 1 Honest Takeaways:**
- **Breaks the 4-gram ceiling & beats the Transformer on long-range delayed recall (`W=2048`):** Adding schema-free directional `kv_attn` slashes `W=512` BPB by **`-0.0829 BPB`** (`1.3349 -> 1.2520`) and `W=2048` delayed-recall BPB by **`-0.1629` to `-0.1828 BPB`** (`1.6732 -> 1.5103` with `wide_w3_a0`, **`1.4904`** with `simhash2_10m`). While the ALiBi Transformer gains virtually nothing from `4×` context (`1.5257 -> 1.5255`, `-0.0002` at `3.17×` eval wall-time blowup `312s -> 989s`), our `vpopcntq` KV ring **drops delayed-recall BPB by `-0.0429` to `-0.0656 BPB`** from `W=512 -> W=2048`, **beating the size-matched FP32 Transformer by `-0.0152` to `-0.0351 BPB`** on delayed-recall tokens.
- **Honest Losses:** (1) On **overall** validation BPB, the FP32 Transformer still wins by **`-0.0355 BPB`** (`1.2165` vs `1.2520`) thanks to smooth dense interpolation on local phrasing. (2) `tm_ctx` alone (`u_ctx`) barely moved overall BPB (`-0.0004`). (3) Moving from `W=512 -> W=2048` slightly raised `unified_tm`'s **overall** BPB (`+0.0033` to `+0.0063`) because the long-window cache table `CW[0]` was calibrated at `W=512` (`cntL` scales up `4×` on non-recall tokens at `W=2048`).

---

## Test 2 — Generative Multi-Hop & Synthesis Eval (`Set B`, 0% Word Overlap, `900` Episodes)

| Arm | Codebook | Type 0 (1-hop, `W=256`): Greedy / Top5 / M16 / Bits (`q0`) | Type 1 (2-hop, `W=512`): Greedy / Top5 / M16 / Bits (`q1`) | Type 2 (Synthesis, `W=256`, NOT in ctx): Greedy / Top5 / M16 / `cat3` / Bits |
| :--- | :---: | :---: | :---: | :---: |
| `u_4gram` | `wide_w3_a0` | 0 / 0 / 0 / 15.48 (`0`) | 0 / 0 / 0 / 14.79 (`0`) | 33 / 157 / 19 / 107 / 7.05 |
| `u_ctx` | `wide_w3_a0` | 0 / 0 / 0 / 15.35 (`0`) | 0 / 0 / 0 / 14.64 (`0`) | 0 / 0 / 1 / 101 / 9.15 |
| `u_full_k1` (`K=1`) | `wide_w3_a0` | 132 / 148 / 88 / 8.15 (`161`) | 15 / 17 / 12 / 12.33 (`0`) | **87** / **199** / 45 / 104 / **5.64** |
| **`u_full_k2` (`K=2`)** | `wide_w3_a0` | 110 / 125 / 73 / 9.29 (`138`) | **71** / **87** / **52** / 10.37 (`69`) | 60 / 183 / 33 / 100 / 5.75 |
| **`u_full_k2_cb10m`** | `simhash2_10m` | **156** / **166** / **144** / **6.58** (`167`) | 63 / 82 / 48 / **8.61** (`46`) | 76 / 172 / **46** / **109** / 6.06 |
| **Causal Transformer** | — | 0 / 0 / 0 / 15.57 (`—`) | 0 / 0 / 0 / 15.34 (`—`) | 8 / 23 / 3 / n/a* / 5.98 |

*Counts are out of `300` episodes per type (`V = 8192`). `cat3` restricts argmax to `{animal, person, vehicle}` (chance = `100/300 = 33.3%`).*

**Test 2 Honest Takeaways:**
- **Decisive Win on Zero-Overlap 1-Hop & 2-Hop Generative Recall:** After `6.06M` tokens (`3,000` Set-A episodes mixed into FineWeb-Edu), the size-matched FP32 Causal Transformer scores **`0/300` (`0.0%`, `15.34–15.57` bits)** on unseen Set-B 1-hop and 2-hop recall. The unified `0 FP` Tsetlin LM hits **`156/300` (`52.0%`)** greedy / **`144/300` (`48.0%`)** `M16-veto` (`6.58` bits) on 1-hop (`u_full_k2_cb10m`) and **`71/300` (`23.7%`)** greedy / **`87/300` (`29.0%`)** top-5 / **`52/300` (`17.3%`)** `M16-veto` on 2-hop (`u_full_k2`), causally proving the second KV tick (`ticks=2` lifts 2-hop greedy **`4.7×`**, `15 -> 71/300`).
- **Codebook Trade-Off Confirmed End-to-End:** Matching the Part A finding in `../concept-tm/`, `cb_simhash2_10m.bin`'s denser pairwise synonym overlap drives higher 1-hop recall (`156/300` vs `110/300`, `M16-veto` `144` vs `73`) and better `W=2048` delayed-recall BPB (`1.4904` vs `1.5103`), while `cb_wide_w3_a0.bin` wins `W=512` overall BPB (`1.2520` vs `1.2537`), 2-hop greedy (`71` vs `63`), and Type-2 `top5` / `ans_bits`.
- **Honest Gap on Non-Extractive Type-2 Synthesis:** On Type 2 (answer `{animal, person, vehicle}` never in context), the unified TM reaches **`87/300` (`29.0%`) greedy** and **`199/300` (`66.3%`) top-5** out of `8,192` words (vs Transformer `8/300` greedy, `23/300` top-5). **However**, 3-way `cat3` discrimination sits near chance (`100–109/300 = 33.3–36.3%`, compared to `u_4gram`'s `107/300`): the direct raw `z_mem0` readout cleanly maps the question opener into the `{animal, person, vehicle}` category frame, but noisy Case-B supervision during FineWeb prose still prevents reliable long-range discrimination of *which* specific category matches the distant Set-B entity.

---

## Test 3 — End-to-End Continual LM (`Domain A → B → C`, ZERO Replay, ZERO Task IDs)

Sequential stream from `../concept-tm/data/`: **Domain A** (Nature/Animals, `1.16M`) → **Domain B** (People/Society, `1.20M`) → **Domain C** (Cosmopedia Science, `1.20M`). All three organs (`tm_ctx`, `kv_attn`, Dual-Key MoE generator) update jointly.

| Model | FP / Size | Train Wall (CPU-s) | A@1 → A@2 → A@3 | Forget A (1→3 / 2→3) | B@2 → B@3 (Forget B) | C@3 | **3-Dom Avg after C** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`u_cont_cons1` (`cons=1`)** | **`0` / 13.54 MiB** | **281.8s (282s)** | **1.1124 → 1.1131 → 1.2468** | +0.1344 / +0.1337 | 1.2464 → 1.2939 (+0.0475) | 1.2153 | **1.2520 BPB** |
| `u_cont_cons0` (`cons=0`) | `0` / 13.54 MiB | 333.9s (334s) | 1.1184 → 1.1605 → 1.4052 | +0.2868 / +0.2447 | 1.2471 → 1.3766 (+0.1295) | **1.1904** | 1.3241 BPB |
| **Causal Transformer (AdamW)** | FP32 / 14.49 MiB | 1,083.7s (~3,908s) | 1.2915 → 1.1987 → 1.2870 | -0.0045* / +0.0883 | 1.2652 → **1.2858** (+0.0205) | 1.1936 | 1.2554 BPB |

*\*Transformer underfit Domain A on 1 epoch (`1.2915` vs TM `1.1124`), improved on Domain B (`1.1987`), then forgot `+0.0883 BPB` on Domain C.*

**Test 3 Honest Takeaways:**
- **Unified TM (`--consolidate 1`) Wins Final 3-Domain Average & Compute:** `u_cont_cons1` beats the size-matched FP32 Causal Transformer on final 3-domain average (**`1.2520` vs `1.2554 BPB`**) and final Domain A retention (**`1.2468` vs `1.2870 BPB`**, `-0.0402`), while training **`3.85×` faster wall-clock (`13.9×` fewer CPU-seconds)**.
- **Consolidation Is Causally Essential:** Enabling `--consolidate 1` across all three organs cuts Domain A forgetting by **`53.1%`** (`+0.2868 -> +0.1344`), cuts Domain B forgetting by **`63.3%`** (`+0.1295 -> +0.0475`), lowers the 3-domain average by **`-0.0721 BPB`**, and runs `15.6%` faster.
- **Honest Limitation (Not Zero Forgetting Yet):** After Domain B, `u_cont_cons1` held Domain A essentially flat (`1.1124 -> 1.1131`, `+0.0007`), but the sharp TinyStories → Cosmopedia Science register shift in Domain C still caused `+0.1344 BPB` forgetting because global mixer/cache tables (`NFw`, `NFb`, `CW`, `G`) are unconsolidated and `bias` still updates on 1/8th of steps.

---

## Uncontended 1-Core CPU Decode Latency (`results_u_tm_latency.json` & `results_u_tf_latency.json`)

Measured sequentially on a 100% idle Xeon AVX2/POPCNT CPU (`1` core, C99 `-O3 -march=native`; Transformer compiled with `-ffast-math` AVX2/FMA in `bench_tf_decode.c`).

| Model | FP | Size | `W = 512` (µs/tok) | `W = 2048` (µs/tok) | Speedup vs FP32 TF (`W=512` / `W=2048`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `u_4gram` | `0` | 10.09 MiB | **9.35** | **9.33** | `154.2×` / `392.4×` |
| `u_ctx` | `0` | 12.41 MiB | **18.45** | **18.17** | `78.1×` / `201.5×` |
| **`u_full_k1` (`K=1`)** | **`0`** | **13.54 MiB** | **38.60** | **86.65** | **`37.4×` / `42.2×`** |
| **`u_full_k2` (`K=2`)** | **`0`** | **13.54 MiB** | **49.54** | **129.47** | **`29.1×` / `28.3×`** |
| **Causal Transformer (`bench_tf_decode`)** | FP32 | 14.49 MiB | 1,441.78 | 3,660.75 | `1.0×` / `1.0×` |

> **Architectural note:** `bench_tf_decode.c` computes the full `V=8192` output projection (`E @ h`) and softmax needed to score or sample a token, whereas `unified_tm` scores or samples a token in `13` binary steps down the concept-sorted output tree (`O(log V)`) paired with hardware `POPCNT` KV scans.

---

## Build & Reproduce
```bash
# 1. Build unified train/val/gen data (requires ../concept-tm/data/cb_wide_w3_a0.bin)
python3 prep_unified_data.py

# 2. Compile unified 0-FP Tsetlin LM and FP32 Transformer latency benchmark
gcc -O3 -std=c99 -Wall -Wextra -Werror -march=native unified_tm.c -o unified_tm
gcc -O3 -march=native -ffast-math bench_tf_decode.c -o bench_tf_decode -lm

# 3. Gate 0 & Test 1/2 ablations
./unified_tm --gate0 --max-val 1000
./unified_tm --arm u_4gram   --use-ctx 0 --use-kv 0         --eval-W 512,2048 --gen data/gen_test.ugen --json results_u_4gram.json
./unified_tm --arm u_ctx     --use-ctx 1 --use-kv 0         --eval-W 512,2048 --gen data/gen_test.ugen --json results_u_ctx.json
./unified_tm --arm u_full_k1 --use-ctx 1 --use-kv 1 --ticks 1 --eval-W 512,2048 --gen data/gen_test.ugen --json results_u_full_k1.json
./unified_tm --arm u_full_k2 --use-ctx 1 --use-kv 1 --ticks 2 --eval-W 512,2048 --gen data/gen_test.ugen --json results_u_full_k2.json
./unified_tm --arm u_full_k2_cb10m --use-ctx 1 --use-kv 1 --ticks 2 \
  --cb ../concept-tm/data/cb_simhash2_10m.bin --counts ../concept-tm/data/word_counts.u32 \
  --eval-W 512,2048 --gen data/gen_test.ugen --json results_u_full_k2_cb10m.json

# 4. Test 3 end-to-end continual LM (Domain A -> B -> C, zero replay)
./unified_tm --arm u_cont_cons1 --continual 1 --consolidate 1 --use-ctx 1 --use-kv 1 --ticks 2 \
  --domA-train ../concept-tm/data/dom_A_train.u16 --domB-train ../concept-tm/data/dom_B_train.u16 --domC-train ../concept-tm/data/dom_C_train.u16 \
  --domA-val ../concept-tm/data/dom_A_val.u16 --domB-val ../concept-tm/data/dom_B_val.u16 --domC-val ../concept-tm/data/dom_C_val.u16 \
  --json results_u_cont_cons1.json

# 5. Size-matched FP32 Causal Transformer baselines & latency
python3 baseline_causal_transformer.py --mode lm --threads 3 --json results_u_tf_lm.json
python3 baseline_causal_transformer.py --mode continual --threads 4 --json results_u_tf_continual.json
./bench_tf_decode 512 2000 && ./bench_tf_decode 2048 1000
```
