# Wall 3: Schema-Free `vpopcntq` Key-Value Attention (`kv-attn-tm/`)

Head-to-head empirical test of **100% pure-integer (`0 FP`, `0 backprop`, `0 Adam`, bit-exact deterministic)** schema-free hardware-`POPCNT` Key-Value Attention over Wall 2/2.5 sparse concept bitboards (`cb_simhash2_10m.bin`) against a **size-matched native C99 FP32 Multi-Head Self-Attention + Global Cross-Attention Transformer** (Adam, exact analytical backprop, pretrained on the exact same 10M-word Wall 2 corpus via `emb_sgns_d64.bin`).

## Gate 0 Verification (Strict `0 FP` + Determinism)
- **Compiler:** `gcc -O3 -std=c99 -Wall -Wextra -Werror -march=native kv_attn_tm.c -o kv_attn_tm` (`COMPILE=OK`, 0 warnings).
- **Source FP Audit:** `0` matches for `\b(float|double|exp|expf|log|logf|tanh|tanhf|sqrt|sqrtf)\b` in `kv_attn_tm.c`.
- **Assembly FP Audit:** `0` FP CPU instruction mnemonics in `objdump -d kv_attn_tm`.
- **Bit-Exact Determinism:** Repeated runs produce bit-exact identical `WEIGHT_HASH = 0x7cc348974e0e1c86` and exact accuracy across all tasks.

## Architecture (`kv_attn_tm.c`, `3.60 MiB` incl. `512 KiB` Codebook)
1. **Schema-Free Directional KV Ring Buffer (`W = 512..2048`, `64 B Key + 64 B Value` per slot):**
   - `Value[i] = z_static[ctx[i]]` (`512`-bit `32/512` sparse concept bitboard).
   - `Key[i] = OR_{left ±6} z_static[j] | rotL1(OR_{right ±6} z_static[j])` — preserves all `512` concept bits in both directions while separating syntactic left/right roles via 1-bit cyclic permutation (`rotL1`). Zero entity schemas, zero POS tags, zero hardcoded predicates.
2. **Concept-Routed Multi-Head Pure-Tsetlin Query Engine (`B = 32`, `H = 4`, `C = 24`, `L = 16`, `pre4 tol = 0`):**
   - Unsupervised concept routing via pure-integer k-medoids `z_bkt` + concept-bitboard hash (`0` task IDs, `0` raw token IDs).
   - Online learned query-frame boilerplate bit mask (`> 90%` constant-bit filter, `0` hardcoded stopwords).
   - Each head votes `64 B` Key-Expansion (`Q_exp_h`), `64 B` Value-Filter (`Q_val_h`), and 4 learned integer gains (`g_L, g_R, g_exp, g_val in [0..32]`).
3. **Unconditional Hardware `POPCNT` Scan + Multi-Tick Working Memory (`K = 1..4` + Inhibition of Return):**
   - Scans all `W` slots unconditionally (`__builtin_popcountll`), updates `z_mem = Value[best_slot]` (winner-take-all, zero majority-vote SNR collapse), and inhibits already-visited `<eos>` spans on ticks `t >= 1`.
4. **Zero-Backprop Local First-Order Training + Maturity Consolidation:**
   - Final tick local target: `i_star[K-1] = argmax_i POPCNT(Value[i], z_target)`.
   - Multi-hop bridge slots (`K >= 2`): schema-free TF-IDF product backward `POPCNT` chaining (`bo * bi / tf^2`) using ONLY `(ctx, qry, target_tok)` — zero intermediate bridge labels.
   - Local `8:1` / `4:1` Bayesian Tsetlin updates + TA Type I/II specialization + maturity consolidation (`--consolidate 1`).

## Benchmark Results (Strict Train Set A vs. Held-Out Zero-Overlap Test Set B)
Datasets (`prep_wall3_data.py`): 50 verified synonym pairs partitioned into **100% disjoint** Train Set A (50 words) and Test Set B (50 words, `overlap = 0`), embedded in real TinyStories / Cosmopedia prose distractors (`dom_{A,B,C}_val.u16`) with 3 competing identical-template facts per episode (zero verb shortcuts, zero positional tie-breaking bias, `0%` fact-query content-word overlap).

### Task 1: Zero-Overlap Long-Range Semantic Recall (`205–509` toks at `W=512`, `811–2042` toks at `W=2048`)
| Model | FP | Size | Train Time | Val A (`W=512`) | **Test B OOD (`W=512`)** | **Test B OOD (`W=2048`)** | Bit Ov (`W=512`) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `surface_copy` (exact token `H1..H4`) | 0 FP | 3.60 MiB | 0.0 s | 0.00% | **0.00%** | **0.00%** | 3.03 / 32 |
| `raw_hv` (random orthogonal `32/512`) | 0 FP | 3.60 MiB | 2.1 s | 42.25% | **34.00%** *(chance)* | **20.00%** | 12.22 / 32 |
| `fp32_transformer` (1-hop, `wd=1e-4`) | FP32 | 2.92 MiB | 186.6 s | 94.00% | **54.33%** | **60.67%** | 20.78 / 32 |
| `fp32_transformer` (1-hop, `wd=1e-2`) | FP32 | 2.92 MiB | 289.8 s | 52.00% | **35.33%** | **36.33%** | 16.41 / 32 |
| `fp32_transformer` (2-hop, byte-matched) | FP32 | 3.67 MiB | 380.3 s | 85.25% | **53.83%** | **48.00%** | 20.82 / 32 |
| **`kv_attn_tm` (`K=1`, `H=4`)** | **0 FP** | **3.60 MiB** | **1.72 s** | **83.25%** | **74.66%** *(+20.3%)* | **61.33%** *(+13.3% vs 2-hop)* | **25.79 / 32** |

### Task 2: Multi-Hop Associative Chaining Without Fixed Predicates (`100+` toks between hops, `0%` overlap, `0` bridge labels)
| Model | Task | Hops / Ticks | Size | Train Time | Val A | **Test B OOD** | Per-Type Test B (`t0`/`t1`/`t2`) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `raw_hv` (null control) | 2-Hop | `K=2` | 3.60 MiB | 4.0 s | 36.75% | 44.83% | chance |
| `kv_attn_tm` (1-tick control) | 2-Hop | `K=1` | 3.60 MiB | 1.68 s | 42.50% | 44.50% | 34.9% / 49.2% / 50.2% |
| `fp32_transformer` (1-hop) | 2-Hop | 1-hop | 2.92 MiB | 200.4 s | 42.00% | 45.50% | 30.7% / 53.8% / 53.4% |
| `fp32_transformer` (2-hop, 5 ep) | 2-Hop | 2-hop | 3.67 MiB | 490.0 s | 41.75% | 44.67% | 35.4% / 48.2% / 51.3% *(saddle)* |
| **`kv_attn_tm` (2-tick + IOR)** | **2-Hop** | **`K=2`** | **3.60 MiB** | **3.76 s** | **75.75%** | **66.33%** | **72.1% / 79.1% / 46.5%** |
| `kv_attn_tm` (3-tick + IOR) | 3-Hop | `K=3` | 3.60 MiB | 4.49 s | — | 51.25% | animal-cluster hop ceiling |
| `fp32_transformer` (3-hop, 5 ep) | 3-Hop | 3-hop | 4.42 MiB | 395.2 s | — | 50.25% | `ln(2)` softmax saddle |

### Task 3a: Sequential Continual Retention (`Domain A -> B -> C`, ZERO Replay, ZERO Task IDs)
| Model | FP | Size | Train Time | `A@A -> A@C` | `FGT A` | `B@B -> B@C` | `FGT B` | `C@C` | **3-Dom Avg** |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `fp32_transformer` (1-hop, Adam) | FP32 | 2.92 MiB | 400.7 s | 24.50% → 7.50% | +17.00% | 40.25% → 28.50% | +11.75% | 58.25% | **31.42%** |
| `kv_attn_tm` (`B=32`, `cons=0`) | 0 FP | 3.60 MiB | 3.29 s | 41.75% → 9.25% | +32.50% | 79.75% → 79.75% | +0.00% | 80.25% | **56.41%** |
| **`kv_attn_tm` (`B=32`, `cons=1`)** | **0 FP** | **3.60 MiB** | **3.17 s** | **55.75% → 55.75%** | **+0.00%** | **81.75% → 81.75%** | **+0.00%** | **83.25%** | **73.58%** |
| `kv_attn_tm` (`B=4` forced-coll, `cons=0`) | 0 FP | 0.88 MiB | 3.42 s | 44.75% → 14.25% | +30.50% | 49.00% → 21.50% | +27.50% | 65.00% | **33.58%** |
| `kv_attn_tm` (`B=4` forced-coll, `cons=1`) | 0 FP | 0.88 MiB | 3.13 s | 54.75% → 52.00% | **+2.75%** | 55.75% → 55.75% | **+0.00%** | 46.00% | **51.25%** |

### Task 3b: Idle 1-Core CPU Latency Shootout (`W = 512` and `W = 2048`, 0 Contention)
| Model | `W=512` KV Scan | `W=512` End-to-End | `W=2048` KV Scan | `W=2048` End-to-End |
| --- | --- | --- | --- | --- |
| **`kv_attn_tm` (`K=1`, `H=4`, `0 FP`)** | **46.33 µs** | **78.62 µs** | **134.05 µs** | **260.91 µs** |
| **`kv_attn_tm` (`K=2`, `H=4`, `0 FP`)** | **94.52 µs** | **128.38 µs** | **273.16 µs** | **406.52 µs** |
| `fp32_transformer` (1-hop, `2.92 MiB`) | 78.77 µs (`1.70×`) | 14,306 µs (`182×`) | 136.02 µs (`1.01×`) | 56,554 µs (`217×`) |
| `fp32_transformer` (2-hop, `3.67 MiB`) | 182.40 µs (`3.94×` vs K1 / `1.93×` vs K2) | 17,733 µs (`226×` / `138×`) | 438.40 µs (`3.27×` / `1.60×`) | 69,365 µs (`266×` / `171×`) |
| `fp32_transformer` (1L Dense `O(W²)` Prefill) | — | 5,478 µs (`70×`) | — | 135,379 µs (`519×`) |

## Reproduce
```bash
python3 kv-attn-tm/prep_wall3_data.py
gcc -O3 -std=c99 -Wall -Wextra -Werror -march=native -ffast-math kv-attn-tm/train_sgns_emb.c -lm -o kv-attn-tm/train_sgns_emb && ./kv-attn-tm/train_sgns_emb
gcc -O3 -std=c99 -Wall -Wextra -Werror -march=native kv-attn-tm/kv_attn_tm.c -o kv-attn-tm/kv_attn_tm
gcc -O3 -std=c99 -Wall -Wextra -Werror -march=native -ffast-math kv-attn-tm/baseline_transformer.c -lm -o kv-attn-tm/baseline_transformer
```
