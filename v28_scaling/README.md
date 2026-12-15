# `v28` / `v29`: Wall #3 Scaling-Law & Pure-Integer CUDA Training Stack

Pure-integer, zero-float, zero-BPTT scaling infrastructure for **`v28` (`v20 + v27`)** and **`v29` (`Hogwild-free WAVE=4096 Pass-1` + `133-bit state & 5-channel echo` + `Pass-3 4-head __popcll attention` + `Sparse signed int4 L1 + Collision-Free int8 TokEmb` + `Hit-Weighted Impact Pruning + 1-ep GPU Masked Recalibration`)**, paired with matched-size GPU neural controls (`RoPE + SwiGLU` Causal Transformer and `Gated-DeltaNet` SSM) across **`50 MB → 250 MB → 1 GB+`** at exact **`16 MB` and `64 MB`** budgets.

## Architecture Overview

| Component | File | Purpose | Precision / Constraint |
|---|---|---|---|
| Shared Math & Key Packing | [`v28_integer_math.h`](v28_integer_math.h) | `__host__ __device__` integer `tanh`, rounding shifts, L1-Adam, 128-bit POPCNT Dice, and exact 14-tier Stage-1 / 9-tier Stage-2 64-bit key packing | Pure integer (`int8`/`int16`/`int32`/`int64`), `0` FP |
| Streaming CMS & Discourse Front-End | [`v28_stream_prefilter.c`](v28_stream_prefilter.c) | Multi-core OpenMP 2-pass Count-Min Sketch (`d=4` saturating `uint16`) + 64-shard exact hash verification + `O(1)` shard mapper + `v28_extract_state_and_echo_c` (133-bit discourse latches + 5-channel 512-tok story-ring echo) | Bounded host RAM (`<= 2 GB` CMS @ `1 GB+` corpus), `0` FP instructions (`objdump` audited), `0` false negatives, `0` false positives |
| Warp-Per-Document CUDA Trainer | [`v28_cuda_trainer.cu`](v28_cuda_trainer.cu) | `__popcll` 4-head attention, **Hogwild-free `WAVE=4096` Pass-1 + L1 shrinkage + GPU masked recalibration**, Pass-3 zero-interference 4-head attention trainer, dense/CSR Stage-1+2 base extractor, 1-block (4-warp) per document **`v29` Sparse signed `int4` L1 + `TokEmb`** (and legacy `v27`) trainer, and dense/sparse `int64` L1-Adam | Pure integer (`0` `float`/`double`), 5-way bit-exact (`max_abs_diff == 0`) with C99 CPU, `< 4 GB` VRAM via `4M`-token shards |
| Scaling-Law Falsification Harness | [`v28_scaling_law_suite.py`](v28_scaling_law_suite.py) | End-to-end 5-way verification, corpus streaming (`FineWeb-Edu` / `WikiText-103` / local), sharded `v29` (`--arch v29`, default) or legacy `v28` (`--arch v28`) GPU sweep, matched `16 MB` / `64 MB` `RoPE-Transformer` & `Gated-DeltaNet` GPU controls, and power-law slope report | Identical lossless `WordBoundaryBPE-8192` & strictly disjoint `Val-100KB` / `Val-500KB` splits |

## Quickstart (Multi-Core CPU + NVIDIA CUDA GPU, `sm_80..sm_120`, `>=16 GB` VRAM)

### 1. Build & Run 5-Way Bit-Exact CPU + GPU Parity Verification
```bash
cd v28_scaling

# Build C99 pre-filter, audit 0 FP instructions, verify bit-exact math & CMS parity on WT2
make test-cpu

# Build CUDA library (`nvcc`) and verify 5-way bit-exact CPU vs GPU parity (`max_abs_diff == 0`),
# including all 30 v27 tensors and all 36 v29 Sparse-int4 + TokEmb tensors:
make test-gpu
```
*(Pass `CUDA_ARCH=sm_89` or `CUDA_ARCH=sm_120` if targeting a specific SM instead of `native`.)*

### 2. Stream & Prepare `50 MB → 250 MB → 1 GB` Corpus + Bounded-RAM CMS Tables
```bash
python3 v28_scaling_law_suite.py \
    --mode prepare_corpus \
    --source fineweb \
    --scales 50m,250m,1g \
    --data-dir ./v28_data
```
*(Supports `--source wikitext103`, `--source fineweb` (`HuggingFaceFW/fineweb-edu`), or `--source local --local-file /path/to/corpus.txt`. Existing `v28_data/` shards are reused 100% unchanged by `--arch v29`!)*

### 3. Run the Wall #3 Scaling-Law Sweep (`16 MB` & `64 MB` Exact Byte Budgets)
```bash
# Pure-integer Tsetlin-LM v29 GPU sharded sweep (reuses cached ./v28_data, writes tsetlin_v29_*.json)
python3 v28_scaling_law_suite.py \
    --mode sweep_tsetlin \
    --arch v29 \
    --scales 50m,250m,1g \
    --budgets 16,64 \
    --data-dir ./v28_data \
    --out-dir ./v28_results

# Matched-size GPU neural controls (RoPE+SwiGLU Transformer & Gated-DeltaNet SSM)
# Default `--neural-quant bf16` matches 2 B/param (8M @ 16 MB, 32M @ 64 MB);
# also pass `--neural-quant int8` for 1 B/param + post-training int8 eval (16M @ 16 MB, 64M @ 64 MB).
python3 v28_scaling_law_suite.py \
    --mode sweep_neural \
    --scales 50m,250m,1g \
    --budgets 16,64 \
    --models transformer,deltanet \
    --neural-quant bf16 \
    --data-dir ./v28_data \
    --out-dir ./v28_results

# Print complete scaling-law comparison table & empirical power-law exponent alpha
python3 v28_scaling_law_suite.py --mode report --out-dir ./v28_results
```

## Bit-Exact Determinism Guarantee

Because both `v27` and `v29` accumulate mini-batch gradients strictly in signed `int32` (`atomicAdd` on two's-complement integers is exact, commutative, and associative) and update weights via pure `int64` Q4 EMA L1-Adam (`v28_integer_math.h`), `v28_cuda_train_v27_joint_epoch` (30 tensors) and `v28_cuda_train_v29_deep_epoch` (36 tensors, incl. sparse token-triggered `TokEmb`) produce **bit-for-bit identical weights (`max_abs_diff == 0`)** to C99 CPU (`tsetlin_v27_entity_kernel.c` / `tsetlin_v29_deep_kernel.c`) for identical `chunk_order` and `batch_chunks`.
