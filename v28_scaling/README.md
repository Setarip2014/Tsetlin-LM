# `v28` / `v29`: Wall #3 Scaling-Law & Pure-Integer CUDA Training Stack

Pure-integer, zero-float, zero-BPTT scaling infrastructure for **`v28` (`v20 + v27`)** and **`v29` (`Hogwild-free WAVE=4096 Pass-1` + `133-bit state & 5-channel echo` + `Pass-3 4-head __popcll attention` + `Sparse signed int4 L1 + Collision-Free int8 TokEmb` + `Hit-Weighted Impact Pruning + 1-ep GPU Masked Recalibration`)**, paired with matched-size GPU neural controls (`RoPE + SwiGLU` Causal Transformer and `Gated-DeltaNet` SSM) across **`50 MB → 250 MB → 1 GB+`** at exact **`16 MB` and `64 MB`** budgets.

## Architecture Overview

| Component | File | Purpose | Precision / Constraint |
|---|---|---|---|
| Shared Math & Key Packing | [`v28_integer_math.h`](v28_integer_math.h) | `__host__ __device__` integer `tanh`, rounding shifts, L1-Adam, 128-bit POPCNT Dice, and exact 14-tier Stage-1 / 9-tier Stage-2 64-bit key packing | Pure integer (`int8`/`int16`/`int32`/`int64`), `0` FP |
| Streaming CMS & Discourse Front-End | [`v28_stream_prefilter.c`](v28_stream_prefilter.c) | Multi-core OpenMP 2-pass Count-Min Sketch (`d=4` saturating `uint16`) + 64-shard exact hash verification + `O(1)` shard mapper + `v28_extract_state_and_echo_c` (133-bit discourse latches + 5-channel 512-tok story-ring echo) | Bounded host RAM (`<= 2 GB` CMS @ `1 GB+` corpus), `0` FP instructions (`objdump` audited), `0` false negatives, `0` false positives |
| Warp-Per-Document CUDA Trainer | [`v28_cuda_trainer.cu`](v28_cuda_trainer.cu) | `__popcll` 4-head attention, **Hogwild-free `WAVE=4096` Pass-1 + L1 shrinkage + GPU masked recalibration**, Pass-3 zero-interference 4-head attention trainer, dense/CSR Stage-1+2 base extractor, 1-block (4-warp) per document **`v29` Sparse signed `int4` L1 + `TokEmb`** (and legacy `v27`) trainer, and dense/sparse `int64` L1-Adam | Pure integer (`0` `float`/`double`), 5-way bit-exact (`max_abs_diff == 0`) with C99 CPU, `< 4 GB` VRAM via `4M`-token shards |
| Scaling-Law Falsification Harness | [`v28_scaling_law_suite.py`](v28_scaling_law_suite.py) | End-to-end 5-way verification, corpus streaming (`FineWeb-Edu` / `WikiText-103` / local), sharded `v29.1` (`--arch v29_1`, default) or legacy `v28` (`--arch v28`) GPU sweep, matched `16 MB` / `64 MB` `RoPE-Transformer` & `Gated-DeltaNet` GPU controls, and power-law slope report | Identical lossless `WordBoundaryBPE-8192` & strictly disjoint `Val-100KB` / `Val-500KB` splits |
| `v30` Multi-Head Bipolar-Delta Header | [`v30_delta_mem.h`](v30_delta_mem.h) | Shared `__host__ __device__` `0/4/8/16`-head `32×32` `int16` Fast-Weight Memory (`0/8/16/32 KB` SRAM, 4 balanced codebooks, continuous `int4` add/sub scoring, `Hebbian / Hard-Delta / Hybrid-Delta`) | Pure integer, `0` FP, shared bit-exact by C99 & CUDA |
| `v30` Hardware `__dp4a` CUDA Trainer | [`v30_cuda_trainer.cu`](v30_cuda_trainer.cu) | Zero-atomic tiled byte-split `__dp4a` GEMMs (`A_up`, `A_out_cls`, `A_u_in`, `A_u_rec`), class-/token-bucketed exclusive-block reductions (`A_out_wrd`, `A_tok_u`), register-resident 16-head Bipolar-Delta state, and `__dp4a` streaming evaluator | `0` FP keywords, 4-way bit-exact (`max_abs_diff == 0`) with `tsetlin_v30_deep_kernel.c`, `< 2.5 GB` VRAM @ `64 MB` |
| `v30` 50m Gate & Scaling Suite | [`v30_scaling_suite.py`](v30_scaling_suite.py) | 4-way `verify_v30` + throughput benchmark, 3-check equal-byte `50m` `16 MB` ablation gate (`gate_50m`), and `16 MB` & `64 MB` `50m → 250m → 1g` slope sweep (`sweep_scaling`) with shard-level step annealing | Reuses cached `./v28_data/` 100% unchanged; writes directly to `./v28_results/` for `--mode report` |

## Quickstart (Multi-Core CPU + NVIDIA CUDA GPU, `sm_80..sm_120`, `>=16 GB` VRAM)

### 1. Build & Run Bit-Exact CPU + GPU Parity Verification
```bash
cd v28_scaling

# Build C99 pre-filter, audit 0 FP instructions, verify bit-exact math & CMS parity on WT2
make test-cpu

# Build v28/v29 CUDA library (`nvcc`) and verify 5-way bit-exact CPU vs GPU parity (`max_abs_diff == 0`)
make test-gpu

# Build v30 __dp4a CUDA library (`nvcc`) and verify 4-way bit-exact CPU vs GPU parity + throughput
make test-v30
```
*(Pass `CUDA_ARCH=sm_89` or `CUDA_ARCH=sm_120` if targeting a specific SM instead of `native`; automatic `-arch=compute_89` PTX JIT fallback is enabled by default.)*

### 2. Stream & Prepare `50 MB → 250 MB → 1 GB` Corpus + Bounded-RAM CMS Tables
```bash
python3 v28_scaling_law_suite.py \
    --mode prepare_corpus \
    --source fineweb \
    --scales 50m,250m,1g \
    --data-dir ./v28_data
```
*(Existing `v28_data/` shards are reused 100% unchanged by `v29.1` and `v30`!)*

### 3. Run `v30` 50m `16 MB` Ablation Gate & `16 MB` / `64 MB` Scaling-Law Sweep
```bash
# 1) Fast 50m <= 16 MB equal-byte ablation gate (Width vs 2L/4L Local-Loss, 0..32KB DeltaMem, 100% vs 90/10 Anchor)
python3 v30_scaling_suite.py \
    --mode gate_50m \
    --data-dir ./v28_data \
    --out-dir ./v28_results

# 2) Run full unattended overnight Wall #3 suite:
#    Job 1: 2L-Joint (16 & 64 MB, 50m -> 250m -> 1g) + per-16-shard Val-100K curve
#    Job 2: 4L-Joint (64 MB, 50m & 1g) + per-16-shard Val-100K curve
#    Job 3: 15x80-tok pure-integer live rollout audit (Greedy + K=4) on 1g 64 MB checkpoints
#    Job 4: Full multi-way Wall #3 scaling report
python3 v30_scaling_suite.py \
    --mode overnight \
    --eval-every-shards 16 \
    --data-dir ./v28_data \
    --out-dir ./v28_results

# (Or run individual stages separately: --mode sweep_scaling, --mode rollout_audit --ckpt ..., and report)
python3 v28_scaling_law_suite.py --mode report --out-dir ./v28_results
```

### 3b. Run `v31` Ternary-Latch Verification & Phase 2 `50m -> 250m` GPU Gate
```bash
# 1) 7-way bit-exact CPU<->GPU parity (48 tensors + T_thr + stats_out + eval + generator)
make test-v31

# (Optional) 5-way bit-exact CPU<->GPU parity for v32 pure-integer DFA modes 1..4
make test-v32

# 2) Fast 16 MB 2L-Joint (H=768, Hs2=480) 50m -> 250m slope gate (DB-STE 50% & 25%, ~13 min, skips 1g)
python3 v30_scaling_suite.py \
    --mode gate_v31 \
    --density-shifts 1,2 \
    --data-dir ./v28_data \
    --out-dir ./v28_results
```

### 4. Legacy `v29.1` Flat-Hybrid & Matched Neural Controls
```bash
python3 v28_scaling_law_suite.py --mode sweep_tsetlin --arch v29_1 --scales 50m,250m,1g --budgets 16,64 --data-dir ./v28_data --out-dir ./v28_results
python3 v28_scaling_law_suite.py --mode sweep_neural --scales 50m,250m,1g --budgets 16,64 --models transformer,deltanet --neural-quant bf16 --data-dir ./v28_data --out-dir ./v28_results
python3 v28_scaling_law_suite.py --mode report --out-dir ./v28_results
```

## Bit-Exact Determinism Guarantee

Because `v27`, `v29`, and `v30` accumulate mini-batch gradients strictly in exact two's-complement `int32` (`v30` via exact byte-split `((int64_t)hi << 8) + lo` `__dp4a` GEMMs and exclusive-block bucketed reductions with zero global atomics on `W_up`, `W_out_cls`, `W_u_in`, `W_u_rec`, `W_out_wrd`, and `W_tok_u`) and update weights via pure `int64` Q4 EMA L1-Adam (`v28_integer_math.h`), GPU training and streaming evaluation produce **bit-for-bit identical tensors and logits (`max_abs_diff == 0`)** to C99 CPU for identical `chunk_order` and `batch_chunks`.
