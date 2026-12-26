# Option B & Path A — 100M-Token Scaling-Law Showdown Kit (`scaling-kit/`)

End-to-end scaling harness built and pre-verified on a 4-core CPU VM and benchmarked on a **16-core Ryzen 9 + RTX 5070 Ti (16 GB VRAM)** desktop across the **3×3 log-spaced scaling curve** (`14 MiB → 64 MiB → 256 MiB` × `6M → 25M → 100M` tokens), **`30M → 30M → 30M` sequential continual learning**, and **idle 1-core cold-DRAM decode latency**, comparing three architectures at exact checkpoint-byte parity:

1. **`unified_tm_scale.c`** (Option B) — Strictly **0-FP** (`GREP_HITS = 0`, `FP_ASM = 0`), zero-backprop, race-safe `pthreads` Unified Concept-KV Tsetlin LM (`V = 8,192 / 16,384 / 32,768`, `W = 512 / 2048 / 4096`, cold-DRAM `__builtin_prefetch`, episodic `vpopcntq` KV retrieval).
2. **`comp_tm_scale.c`** (Path A) — Strictly **0-FP** (`GREP_HITS = 0`, `FP_ASM = 0`), zero-deep-backprop, zero-BPTT **Compositional Integer + Residual-Boosted Tsetlin LM** built to break `unified_tm_scale`'s flat data-scaling slope while keeping O(1) cold-DRAM single-core decode and zero-forgetting continual learning.
3. **`train_transformer_scale.py`** — Non-strawman modern PyTorch CUDA Causal Transformer (**RMSNorm + SwiGLU + RoPE/ALiBi + FlashAttention/SDPA + BF16 + Cosine AdamW**) matched at **both FP32 and BF16 byte parity** (`~66M` FP32 params and `~133M` BF16 params at `254 MiB`), plus optional per-channel INT8 weight-quantized evaluation.

---

## 1. Quick Start on Desktop (16-Core CPU + 16 GB CUDA GPU)

### Path A Showdown (`comp_tm_scale.c` — reuses existing desktop data & saved GPU Transformer JSONs)

If you already ran `run_scaling_grid.sh` on desktop (`data/v16384/` and `results_desktop_v16384/` exist), drop `comp_tm_scale` directly onto the same 4-way scoreboard **without re-running PyTorch**:

```bash
cd scaling-kit
git pull origin main

# Runs comp_tm_scale across 14m/64m/256m x 6M/25M/100M + 30Mx3 continual (64m, 256m)
# + idle 1-core cold-DRAM decode, and regenerates results_desktop_v16384/SCALING_REPORT.md:
THREADS=16 V=16384 bash run_comp_showdown.sh

# Optional fast pass (14m + 64m first, then 256m later; resumable by default):
TIERS="14m 64m" CONT_TIERS="64m"  THREADS=16 V=16384 bash run_comp_showdown.sh
TIERS="256m"    CONT_TIERS="256m" THREADS=16 V=16384 bash run_comp_showdown.sh
```

### Full Option B Pipeline (from scratch, downloads corpora + trains GPU Transformers)

```bash
cd scaling-kit
DOWNLOAD=1 THREADS=16 V=16384 bash run_scaling_grid.sh
```

Resumable by default — any completed arm whose JSON exists in `results_desktop_v16384/` is skipped automatically (`FORCE=1` to overwrite).

---

## 2. Byte-Matched Model Parity (`V = 16,384`, `M = 1024, K = 64`)

| Tier | `unified_tm_scale` (0-FP) | `comp_tm_scale` (0-FP) | Modern TF (FP32 parity) | Modern TF (BF16 parity) |
|---|---|---|---|---|
| **`14m`** | `B=64 C=64 wlog=19 nclog=22` (**14.65 MiB**) | `D=96 d_core=384 nclog=21` (**13.49 MiB**) | `d=128 L=8 H=4 ff=384` (3.80M, 14.51 MiB) | `d=256 L=4 H=4 ff=768` (7.60M, 14.50 MiB) |
| **`64m`** | `B=512 C=64 wlog=24 nclog=24` (**62.95 MiB**) | `D=256 d_core=1024 nclog=24` (**59.41 MiB**) | `d=384 L=6 H=6 ff=1024` (16.91M, 64.52 MiB) | `d=512 L=8 H=8 ff=1344` (33.30M, 63.52 MiB) |
| **`256m`** | `B=1024 C=128 wlog=26 nclog=26` (**252.95 MiB**) | `D=384 d_core=1024 nclog=26` (**219.96 MiB**) | `d=640 L=11 H=10 ff=1792` (66.37M, 253.18 MiB) | `d=768 L=17 H=12 ff=2048` (132.93M, 253.55 MiB) |

---

## 3. Desktop Option B Showdown Results (16-Core Ryzen 9 + RTX 5070 Ti, `V = 16,384`)

Summary of the full desktop run (`results_desktop_v16384/SCALING_REPORT.md`):

| Metric (`256m` Tier, `100M` Tokens unless noted) | `unified_tm_scale` (0-FP) | TF (FP32 parity) | TF (BF16 parity) |
|---|---:|---:|---:|
| **In-Distribution Prose (`W=512`)** | 1.3097 BPB | 1.0297 BPB | **1.0254 BPB** |
| **Long-Context Prose (`W=2048`)** | 1.3077 BPB | 1.2286 BPB | **1.1439 BPB** |
| **Extrapolated Context (`W=4096`)** | 1.3097 BPB | 1.3743 BPB | **1.2925 BPB** |
| **Data Scaling Slope @ `256m` (`W=2048` / `W=512`)** | `-0.0096` / `-0.0096` | `-0.0334` / `-0.0934` | **`-0.0582` / `-0.0936`** |
| **Episodic Recall (`T0` / `T1` / `T2 cat3`, zero-overlap)** | **202/300** / 29–91/300 / **48.7–54.3%** | 0/300 / 0/300 / 33.3% | 0/300 / 0/300 / 35.3% |
| **Continual `30M×3` Forgetting (Dom A / Dom B)** | **`+0.0266` / `+0.0497`** (avg 1.2578) | `+0.0731` / `+0.1292` (avg 1.0566) | `+0.0812` / `+0.1413` (avg 1.0670) |
| **Idle 1-Core Cold-DRAM Decode (`W=4096`, Ryzen 9)** | **51.45 µs/tok** (**19,436 tok/s**) | 25,015 µs/tok (**486.2×** slower) | 40,752 µs/tok (**792.1×** slower) |

**Diagnosis of the Option B split decision:**
1. **Unbeaten moats:** At `256m / W=4096`, `unified_tm_scale` hit **51.45 µs/tok** on 1 CPU core (**486×–792×** faster than CPU Transformers), kept `3×` lower continual forgetting (`+0.0266` vs `+0.0812` on Dom A), showed zero context-length degradation from `W=512 → 4096` (while RoPE Transformers degraded `+0.27..+0.34` BPB), and dominated unseen-synonym episodic recall (`200–205/300` Type 0 vs `0/300`).
2. **The flat data-scaling wall:** `unified_tm_scale`'s prose BPB plateaued past `6M` tokens (`14m: +0.0012`, `64m: -0.0034`, `256m: -0.0096`) because its Dual-Key MoE + n-gram tables are **exact-hash memorizers** with no shared compositional representation space to absorb `25M → 100M` tokens.
3. **100M-token Type 1 saturation fix:** Type 1 dropped `91 → 29/300` at `100M` tokens due to unbounded `W_val/W_rel/W_mode` updates in `ukvq_train_tick_locked`. `unified_tm_scale.c` now includes a `q_seen[qb] >= 180U` maturity guard (1/32 thinning once mature) to prevent saturation on long runs.

---

## 4. Path A Breakthrough — `comp_tm_scale.c` (Strictly 0-FP Compositional Scaling)

To break `unified_tm_scale`'s flat data-scaling ceiling without giving up **0-FP exactness**, **continual retention**, or **O(1) cold-DRAM single-core decode**, `comp_tm_scale.c` replaces flat hashed n-gram memorization with a pure-integer compositional trunk + residual-boosted sparse Tsetlin/n-gram + 3-scale cache predictor:

- **Zero-FP Compositional Core:** 512-byte pure-integer `C_RSQRT[2][128]` LUT (`0` `isqrt`/`idiv` in inner loops), **Odd-Symmetric Q2 Integer AdamW** (`f(-x) == -f(x)` fixing two's-complement DC drift), Pre-Norm Residual ReLU Core MLP (`core_A, core_bias, core_C`), Monarch cross-block mixer `M_mix`, and PyTorch-parity `dot >> 9` 14-level semantic binary output tree.
- **Residual-Decoupled Dual-Error Boosting:** The compositional core trains on pure semantic error (`err_sem`, zero n-gram gradient stealing), while hashed `NC` + 3-scale `W=4096` Cache combiners train strictly on the remaining full error (`err_full`) via register-bucketed, utility-consolidated integer updates.
- **Scope note:** `comp_tm_scale.c` targets the prose scaling slope, continual learning, and O(1) cold-DRAM decode. Episodic `gen_test.ugen` Type 0/1/2 KV retrieval remains in `unified_tm_scale.c` and will be welded onto `comp_tm_scale` once the desktop 100M-token scaling curve is verified.

### A. Zero-FP, Gate 0, Determinism & 4-Thread Concurrency Parity (`results_comp_vm/`)
- **Strict 0-FP Audit:** `GREP_HITS = 0`, `FP_ASM = 0` (`objdump -d` on both `comp_tm_scale` and `unified_tm_scale`, compiled with `-O3 -std=c99 -Wall -Wextra -Werror -Wmaybe-uninitialized -march=native -pthread`).
- **Exact Gate 0 (`g0_{14m,64m,256m}.json`):** `14.0000` bits/tok (`2.3479` BPB) across `14m` (`13.49 MiB`), `64m` (`59.41 MiB`), and `256m` (`219.96 MiB`).
- **1-Thread Bit-Exact Determinism (`det_1t_{a,b}.json`, 250K tok × 2):** Identical `WEIGHT_HASH = 0x4c68fb4c4234522c`, `1.4756` BPB.
- **1-Thread vs. 4-Thread Parity (`par_{1t,4t}.json`, 1M tok, `14m`):** `1t` = `1.4303` (`W512`) / `1.4276` (`W2048`) vs. `4t` = `1.4321` (`+0.0018`) / `1.4293` (`+0.0017`) — passes the `< 0.002` BPB concurrency parity gate at `2.64×` speedup on 4 VM cores.

### B. Data & Size Scaling Verification on 4-Core VM (`V = 16,384`, `results_comp_vm/`)

| Model / Tier | Size | Tokens | `W=512` BPB | `W=2048` BPB | `W=4096` BPB | `W=2048` Recall BPB | Eval Speed | Train (4t VM) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Pure 0-FP Core (`14m`, `NC=0, Cache=0`) | 8.49 MiB | 1M | 1.4997 | — | — | — | 17.9 µs/t | 29.3 s |
| Pure 0-FP Core (`14m`, `NC=0, Cache=0`) | 8.49 MiB | 3M | 1.4478 | — | — | — | 17.7 µs/t | 84.4 s |
| Pure 0-FP Core (`14m`, `NC=0, Cache=0`) | 8.49 MiB | 6M | **1.4240** | — | — | — | 19.4 µs/t | 169.8 s |
| **`comp_tm_scale` (`14m`, default `moe=0`)** | 13.49 MiB | 1M | 1.4317 | 1.4289 | 1.4312 | 1.6029 | 21.7 µs/t | 32.3 s |
| **`comp_tm_scale` (`14m`, default `moe=0`)** | 13.49 MiB | 3M | 1.3899 | 1.3875 | 1.3896 | 1.5641 | 20.6 µs/t | 96.5 s |
| **`comp_tm_scale` (`14m`, default `moe=0`)** | 13.49 MiB | 6M | 1.3709 | 1.3686 | 1.3706 | 1.5434 | 20.9 µs/t | 189.2 s |
| **`comp_tm_scale` (`14m`, default `moe=0`)** | 13.49 MiB | **10M** | **1.3537** | **1.3520** | **1.3539** | **1.5253** | **20.8 µs/t** | 316.0 s |
| **`comp_tm_scale` (`64m`, default `moe=0`)** | 59.41 MiB | 1M | 1.4177 | 1.4155 | 1.4178 | 1.5881 | 58.6 µs/t | 103.5 s |
| **`comp_tm_scale` (`64m`, default `moe=0`)** | 59.41 MiB | **3M** | **1.3784** | **1.3765** | **1.3787** | **1.5508** | **61.3 µs/t** | 304.6 s |
| **`comp_tm_scale` (`256m`, default `moe=0`)** | 219.96 MiB | 1M | 1.4144 | 1.4124 | 1.4146 | 1.5832 | 84.5 µs/t | 142.3 s |

- **Ceiling broken:** Pure 0-FP Core (`14m`, `1M → 6M`) scales at log-log slope **`-0.0292`** (beating the RTX 5070 Ti `14m / 6M` BF16 Transformer `1.4837` at `W=512` by `-0.0597` BPB with zero n-grams/cache). Full `comp_tm_scale` (`14m`, `1M → 10M`) holds an unbroken **`-0.0238`** data slope @ `W=2048` (`-0.0241` @ `W=512`), reaching **`1.3520` BPB at 10M tokens** — beating `unified_tm_scale` `14m / 100M` (`1.4125`) by `-0.0605` BPB and beating the RTX 5070 Ti `14m / 100M` FP32 Transformer (`1.3608`) with **10× less data**. `64m` scales even steeper (`1M → 3M` slope **`-0.0254`**).
- **MoE ablation (`14m / 3M`, `boost_m{0,1,2}_14m_3m.json`):** `moe=0` (default, `1.3879` @ `W2048`, `20.0 µs/t`) beat both `moe=2` sparse integer SwiGLU (`1.3961`, `25.3 µs/t`) and `moe=1` pure-Tsetlin clause experts (`1.3992`, `32.6 µs/t`).

### C. Continual Learning (`3M × 3` Wiki → UltraChat → FineWeb-Edu, `V = 16,384`, 0 Replay, 0 Task IDs)

| Arm (`14m` Tier) | Size | Dom A (final) | Dom A Forget | Dom B (final) | Dom B Forget | Dom C (plasticity) | **3-Dom Avg BPB** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`comp_tm_scale` (`cons=1`)** | **13.49 MiB** | **1.3308** | **`-0.0057`** | **1.3185** | **`+0.0172`** | **1.3737** | **1.3410** |
| `unified_tm_scale` (`cons=1`) | 14.65 MiB | 1.3226 | `-0.0075` | 1.3059 | `+0.0129` | 1.4083 | 1.3456 |
| `comp_tm_scale` (`cons=0` ablation) | 13.49 MiB | 1.3796 | `+0.0388` | 1.3493 | `+0.0777` | 1.3727 | 1.3672 |

Consolidation yields **net positive backward transfer (`-0.0057`)** on Domain A, cuts Domain B forgetting **4.5×** (`+0.0777 → +0.0172`) with only `+0.0010` plasticity tax on Domain C, and beats `unified_tm_scale` overall (`1.3410` vs `1.3456`) while cutting Domain C BPB by `-0.0346`.

### D. Idle 1-Core Cold-DRAM Decode Latency (`V = 16,384`, VM 1-Core, Strictly O(1) in `W`)

| Tier | `W` | `comp_tm_scale` (0-FP) µs/tok | `unified_tm_scale` µs/tok | TF FP32 µs/tok | Comp vs. FP32 | TF BF16 µs/tok | Comp vs. BF16 |
|---|---|---:|---:|---:|---:|---:|---:|
| `14m` (`13.49 MiB`) | 512 / 2048 / 4096 | **29.70 / 28.55 / 27.93** | 43.73 / 73.08 / 110.36 | 1,292 / 3,187 / 6,842 | **43.5× – 244.9×** | 1,765 / 3,610 / 6,737 | **59.4× – 241.2×** |
| `64m` (`59.41 MiB`) | 512 / 2048 / 4096 | **98.17 / 101.20 / 102.67** | 48.19 / 75.23 / 110.47 | 7,090 / 12,088 / 21,771 | **72.2× – 212.0×** | 10,624 / 26,471 / 42,242 | **108.2× – 411.4×** |
| `256m` (`219.96 MiB`) | 512 / 2048 / 4096 | **144.48 / 142.16 / 144.82** | 69.28 / 95.22 / 133.43 | 31,873 / 56,832 / 91,587 | **220.6× – 632.4×** | 42,480 / 93,038 / 144,311 | **294.0× – 996.4×** |

---

## 5. Option B Pre-Launch Verification Results (4-Core CPU VM)

### A. Zero-FP & Exactness Audits
- **`cb_build_scale.c`**: `GREP_HITS = 0`, `FP_ASM = 0`, peak RAM `<= 2.0 GiB` even at `V = 32,768` (row-banded `BAND_ROWS = 4096`), **100% bit-exact match** across 1t, 4t, and original `concept-tm/cb_build.c` (`0x105d2a636243daca`, **3.07×** faster on 4 cores).
- **`unified_tm_scale.c`**: `GREP_HITS = 0`, `FP_ASM = 0`, exact **Gate 0** (`13.0000` at `V = 8,192`, `14.0000` at `V = 16,384`, `15.0000` at `V = 32,768`), **100% 1-thread bit-exact determinism** (`0xc1172b4f2bd31df3` across repeated runs).

### B. Guardrail 3 — Fixing the 14.7% `<unk>` Tax & 120M-Token `M = 1024` Codebooks
Built on 120M tokens (45% FineWeb-Edu + 35% Wikipedia + 20% UltraChat) in 27–53s on 4 CPU cores (`results_cb_scale_vm.json`):

| Codebook | `V` | FineWeb `<unk>` | Val `<unk>` | Syn AUROC | Strict 1-of-5 | T0 Entity Oracle | T1 Obj Oracle | T2 Place 1-of-3 Oracle | Build (4t) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `old_v8k_38m` (TinyStories+wide) | 8,192 | 14.70% | 14.7% | 0.9245 | 0.800 | 91.67% | 95.83% | 59.17% | — |
| `v8k_120m_w3a0` | 8,192 | 11.05% | 12.03% | **0.9582** | **0.900** | 87.30% | 81.25% | **67.08%** | 27.4 s |
| `v16k_120m_w3a0` (uncapped ctx) | 16,384 | **6.43%** | **7.29%** | 0.9372 | 0.867 | 77.98% | 83.33% | 60.00% | 35.8 s |
| **`v16k_ctx8k`** (`--ctx-cap 8192`) | **16,384** | **6.43%** | **7.29%** | **0.9480** | **0.855** | **84.33%** | **81.25%** | 57.50% | 34.4 s |
| `v16k_ctx4k` (`--ctx-cap 4096`) | 16,384 | **6.43%** | **7.29%** | 0.9345 | 0.807 | **90.87%** | 79.17% | 50.83% | 39.8 s |
| `v32k_ctx4k` (`--ctx-cap 4096`) | 32,768 | **3.63%** | **4.21%** | 0.9157 | 0.809 | 86.71% | **85.42%** | 57.08% | 49.4 s |

### C. Guardrail 4 — 6M-Token 1-Thread vs. 4-Thread Concurrency Parity Gate (`unified_tm_scale`)
Tested on `unified-tm/data/lm_train.u16` (`6.06M` tokens, `V = 8,192`) and `concept-tm/data/dom_{A,B,C}` (`consolidate = 1`):

| Gate | Arm | Threads | Train Time | Speedup | Key Metric | Delta vs. 1t |
|---|---|---:|---:|---:|---|---:|
| **6.06M LM (`W=512`)** | `lm6m_1t` | 1 | 451.6 s | 1.00× | `BPB = 1.2489` (`W=2048`: `1.2470`) | — |
| **6.06M LM (`W=512`)** | **`lm6m_4t`** | **4** | **123.6 s** | **3.65×** | **`BPB = 1.2447`** (`W=2048`: **`1.2439`**) | **`-0.0042` (PASS)** |
| **Continual (`cons=1`)** | `cont_1t` | 1 | 243.8 s | 1.00× | `3-Dom Avg = 1.2238` (Dom A forget `+0.0354`) | — |
| **Continual (`cons=1`)** | **`cont_4t`** | **4** | **60.4 s** | **4.04×** | **`3-Dom Avg = 1.2192`** (Dom A **`+0.0240`**, Dom B **`+0.0123`**) | **`-0.0046` (PASS)** |

### D. `unified_tm_scale` Idle 1-Core Cold-DRAM Decode Latency (`V = 16,384`, `results_vm/cold_dram_latency.json`)

| Tier | `W` | Tsetlin (0-FP) µs/tok | TF FP32 µs/tok | Speedup vs. FP32 | TF BF16 µs/tok | Speedup vs. BF16 |
|---|---|---:|---:|---:|---:|---:|
| `14m` (`14.65 MiB`) | 512 / 2048 / 4096 | **43.73 / 73.08 / 110.36** | 1,291.7 / 3,187.0 / 6,842.1 | **29.5× – 62.0×** | 1,765.4 / 3,609.6 / 6,737.4 | **40.4× – 61.0×** |
| `64m` (`62.95 MiB`) | 512 / 2048 / 4096 | **48.19 / 75.23 / 110.47** | 7,089.7 / 12,087.5 / 21,770.8 | **147.1× – 197.1×** | 10,624.2 / 26,471.3 / 42,241.8 | **220.5× – 382.4×** |
| **`256m` (`252.95 MiB`)** | **512 / 2048 / 4096** | **69.28 / 95.22 / 133.43** | 31,872.7 / 56,831.6 / 91,587.2 | **460.1× – 686.4×** | 42,479.6 / 93,038.0 / 144,310.7 | **613.2× – 1,081.5×** |

*Roofline note:* `bench_tf_decode_scale.c` is a clean `-O3 -march=native -ffast-math` C99 single-core reference without vendor BLAS/AMX kernels. Even against an idealized memory-bandwidth-saturated dense GEMV streaming 254 MiB from 40 GB/s DRAM (`~6,350 µs/tok` physical floor), both `unified_tm_scale` (`133.43 µs/tok` VM / `51.45 µs/tok` Ryzen 9) and `comp_tm_scale` (`144.82 µs/tok` VM, strictly O(1) in `W`) beat the dense DRAM-bandwidth floor by **>44×**.

---

## 6. Files in `scaling-kit/`

- `comp_tm_scale.c` — Path A strictly 0-FP Compositional Integer + Residual-Boosted Tsetlin LM (`14m / 64m / 256m`, `W <= 4096`, `--continual`, `--bench-decode`).
- `unified_tm_scale.c` — Option B strictly 0-FP Unified Concept-KV Tsetlin LM (`14m / 64m / 256m`, `W <= 4096`, `vpopcntq` KV retrieval + Type 1 maturity guard).
- `cb_build_scale.c` — Row-banded, lock-free `pthreads` 0-FP Reflective SimHash codebook builder (`V <= 32,768`, `--ctx-cap`).
- `prep_scaling_data.py` — Strictly disjoint multi-domain corpus + Set-A/B episode + `30M×3` continual dataset builder (`--download` supported).
- `train_transformer_scale.py` — Modern PyTorch CUDA Causal Transformer (`RMSNorm + SwiGLU + RoPE/ALiBi + SDPA + BF16 + Cosine AdamW + INT8 eval`).
- `bench_tf_decode_scale.c` & `bench_cold_dram.py` — Single-core cold-DRAM autoregressive decode latency suite (`FP32` and `BF16`).
- `probe_cb_scale.py` — Intrinsic & Set-B Type 0/1/2 oracle probe across `V = 8K / 16K / 32K`.
- `run_comp_showdown.sh` — Desktop Path A runner (appends `comp_tm_scale` directly onto existing `results_desktop_v16384/`).
- `run_scaling_grid.sh` & `summarize_scaling.py` — Full desktop 3×3 scaling runner and unified 4-way Markdown slope report generator.
- `results_cb_scale_vm.json`, `results_vm/`, `results_comp_vm/` — All VM verification JSON logs and preview report.
