# Option B — 100M-Token Scaling-Law Showdown Kit (`scaling-kit/`)

End-to-end scaling harness built and pre-verified on a 4-core CPU VM, ready to drop straight onto a **16-core Ryzen 9 + RTX 5070 Ti (16 GB VRAM)** desktop to measure the exact **3×3 log-spaced scaling curve** (`14 MiB → 64 MiB → 256 MiB` × `6M → 25M → 100M` tokens) and **`30M → 30M → 30M` continual learning track** comparing:

1. **`unified_tm_scale.c`** — Strictly **0-FP** (`GREP_HITS = 0`, `FP_ASM = 0`), zero-backprop, race-safe `pthreads` Unified Concept-KV Tsetlin LM (`V = 8,192 / 16,384 / 32,768`, `W = 512 / 2048 / 4096`, cold-DRAM `__builtin_prefetch`).
2. **`train_transformer_scale.py`** — Non-strawman modern PyTorch CUDA Causal Transformer (**RMSNorm + SwiGLU + RoPE/ALiBi + FlashAttention/SDPA + BF16 + Cosine AdamW**) matched at **both FP32 and BF16 byte parity** (`~66M` FP32 params and `~133M` BF16 params at `254 MiB`), plus optional per-channel INT8 weight-quantized evaluation.

---

## 1. Quick Start on Desktop (16-Core CPU + 16 GB CUDA GPU)

```bash
cd scaling-kit

# Full automated pipeline (downloads HuggingFace parquet shards if not already in ./raw_parquet,
# builds 120M M=1024 codebook, runs 3x3 scaling grid + 30Mx3 continual track + cold-DRAM latency,
# and writes results_desktop_v16384/SCALING_REPORT.md):
DOWNLOAD=1 THREADS=16 V=16384 bash run_scaling_grid.sh
```

Resumable by default — any completed arm whose JSON exists in `results_desktop_v16384/` is skipped automatically. Run subsets if desired:

```bash
# Example: fast 14m + 64m pass first, then 256m later
TIERS="14m 64m" BUDGETS="6m 25m 100m" CONT_TIERS="64m" THREADS=16 bash run_scaling_grid.sh
TIERS="256m"    BUDGETS="6m 25m 100m" CONT_TIERS="256m" THREADS=16 bash run_scaling_grid.sh
```

**Estimated desktop wall-clock (16-core Ryzen 9 + RTX 5070 Ti):**
- Data prep (`120M` codebook + `100M` LM + `30M×3` continual): ~4–6 min
- `120M` `V = 16,384` `M = 1024` codebook (`16` threads): ~10–12 s
- `unified_tm_scale` `100M` tokens (`16` threads): ~7 min (`14m`), ~9 min (`64m`), ~12–14 min (`256m`)
- PyTorch CUDA Transformer `100M` tokens (`BF16 + FlashAttention + torch.compile`): ~3–15 min per tier

---

## 2. Byte-Matched Model Parity (`V = 16,384`, `M = 1024, K = 64`)

| Tier | `unified_tm_scale` (0-FP) | Exact Size | Modern TF (FP32 parity) | Exact Size | Modern TF (BF16 parity) | Exact Size |
|---|---|---:|---|---:|---|---:|
| **`14m`** | `B=64 C=64 wlog=19 nclog=22 ncskip=18 ws=17` | **14.65 MiB** | `d=128 L=8 H=4 ff=384` (3.80M params) | 14.51 MiB | `d=256 L=4 H=4 ff=768` (7.60M params) | 14.50 MiB |
| **`64m`** | `B=512 C=64 wlog=24 nclog=24 ncskip=21 ws=20 +xskip` | **62.95 MiB** | `d=384 L=6 H=6 ff=1024` (16.91M params) | 64.52 MiB | `d=512 L=8 H=8 ff=1344` (33.30M params) | 63.52 MiB |
| **`256m`** | `B=1024 C=128 wlog=26 nclog=26 ncskip=24 ws=22 +xskip` | **252.95 MiB** | `d=640 L=11 H=10 ff=1792` (66.37M params) | 253.18 MiB | `d=768 L=17 H=12 ff=2048` (132.93M params) | 253.55 MiB |

---

## 3. Pre-Launch Verification Results (4-Core CPU VM)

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

**Honest scientific finding on Guardrail 3:**
1. Expanding `V` to `16,384` / `32,768` cuts FineWeb-Edu `<unk>` by **2.3×–4.1×** (`14.7% → 6.43% / 3.63%`).
2. Adding `--ctx-cap 8192` eliminates high-`V` rare-column PPMI dilution, lifting `V = 16,384` AUROC (`0.9372 → 0.9480`) and entity-synonym oracle (`78.0% → 84.3%`; `90.9%` at `ctx4k`).
3. On the 120M formal corpus, the 4 geographic Set-B place pairs climbed cleanly (`lake/pond` `15% → 88%`, `mountain/hill` `33% → 54–77%`, `forest/woods` `100%`, `town/village` `100%` — averaging **80%+**), while **`house/hut` dropped to `4–6%`** due to static-code polysemy (`"White House"`, `"House of Representatives"` in Wikipedia/FineWeb-Edu vs. dwelling `"hut"`). That holds the 5-pair Type 2 oracle at `58–67%` until contextualized polysemy disambiguation is added to keys.

### C. Guardrail 4 — Mandatory 6M-Token 1-Thread vs. 4-Thread Concurrency Parity Gate
Tested on `unified-tm/data/lm_train.u16` (`6.06M` tokens, `V = 8,192`) and `concept-tm/data/dom_{A,B,C}` (`consolidate = 1`):

| Gate | Arm | Threads | Train Time | Speedup | Key Metric | Delta vs. 1t |
|---|---|---:|---:|---:|---|---:|
| **6.06M LM (`W=512`)** | `lm6m_1t` | 1 | 451.6 s | 1.00× | `BPB = 1.2489` (`W=2048`: `1.2470`) | — |
| **6.06M LM (`W=512`)** | **`lm6m_4t`** | **4** | **123.6 s** | **3.65×** | **`BPB = 1.2447`** (`W=2048`: **`1.2439`**) | **`-0.0042` (PASS)** |
| **Continual (`cons=1`)** | `cont_1t` | 1 | 243.8 s | 1.00× | `3-Dom Avg = 1.2238` (Dom A forget `+0.0354`) | — |
| **Continual (`cons=1`)** | **`cont_4t`** | **4** | **60.4 s** | **4.04×** | **`3-Dom Avg = 1.2192`** (Dom A **`+0.0240`**, Dom B **`+0.0123`**) | **`-0.0046` (PASS)** |

*(The concurrency parity gate caught and resolved two genuine bugs before desktop launch: `u_cons_skip` previously skipped `*upd` tracking when `consolidate = 0`, causing 4× calibration overshoot, and `structured_non_ext` previously checked only Tick 0, tripping early-return on 2-hop Type 1 queries. Both are fixed and verified.)*

### D. `V = 16,384` Early Scaling Signal (`14m → 64m`, 6M Tokens, 4 Threads)

| Tier | Size | `W=512` BPB | `W=2048` BPB | `W=4096` BPB | `W=2048` Recall BPB | Type 0 | Type 1 | Type 2 `cat3` (`syn\|Q0`) | Train Time (4t) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `14m` | 14.65 MiB | 1.4042 | 1.3999 | 1.4020 | 1.5633 | 179/300 | 67/300 | 152/300 (`89.1%`) | 126.4 s |
| **`64m`** | **62.95 MiB** | **1.3605** | **1.3566** | **1.3585** | **1.5161** | **201/300** | **78/300** | **156/300 (`92.9%`)** | **144.8 s** |
| **Delta** | **4.30×** | **-0.0437** | **-0.0433** | **-0.0435** | **-0.0472** | **+22** | **+11** | **+4 (`cat3\|hit = 92.6%`)** | **+14.6%** |

### E. Idle 1-Core Cold-DRAM Autoregressive Decode Latency (`V = 16,384`, `results_vm/cold_dram_latency.json`)

| Tier | `W` | Tsetlin (0-FP) µs/tok | TF FP32 µs/tok | Speedup vs. FP32 | TF BF16 µs/tok | Speedup vs. BF16 |
|---|---|---:|---:|---:|---:|---:|
| `14m` (`14.65 MiB`) | 512 | **43.73** | 1,291.7 | **29.5×** | 1,765.4 | **40.4×** |
| `14m` (`14.65 MiB`) | 2048 | **73.08** | 3,187.0 | **43.6×** | 3,609.6 | **49.4×** |
| `14m` (`14.65 MiB`) | 4096 | **110.36** | 6,842.1 | **62.0×** | 6,737.4 | **61.0×** |
| `64m` (`62.95 MiB`) | 512 | **48.19** | 7,089.7 | **147.1×** | 10,624.2 | **220.5×** |
| `64m` (`62.95 MiB`) | 2048 | **75.23** | 12,087.5 | **160.7×** | 26,471.3 | **351.9×** |
| `64m` (`62.95 MiB`) | 4096 | **110.47** | 21,770.8 | **197.1×** | 42,241.8 | **382.4×** |
| **`256m` (`252.95 MiB`)** | 512 | **69.28** | 31,872.7 | **460.1×** | 42,479.6 | **613.2×** |
| **`256m` (`252.95 MiB`)** | 2048 | **95.22** | 56,831.6 | **596.8×** | 93,038.0 | **977.1×** |
| **`256m` (`252.95 MiB`)** | **4096** | **133.43** | 91,587.2 | **686.4×** | 144,310.7 | **1,081.5×** |

*Roofline note:* `bench_tf_decode_scale.c` is a clean `-O3 -march=native -ffast-math` C99 single-core reference without vendor BLAS/AMX kernels. Even against an idealized memory-bandwidth-saturated dense GEMV streaming 254 MiB from 40 GB/s DRAM (`~6,350 µs/tok` physical floor), **`133.43 µs/tok` (`7,495 tok/s` on 1 core) beats the dense DRAM-bandwidth floor by >47×** because routed sparse clauses + software prefetch touch only a few kilobytes of the 253 MiB checkpoint per token.

---

## 4. Files in `scaling-kit/`

- `cb_build_scale.c` — Row-banded, lock-free `pthreads` 0-FP Reflective SimHash codebook builder (`V <= 32,768`, `--ctx-cap`).
- `unified_tm_scale.c` — Race-safe `pthreads` 0-FP Unified Concept-KV Tsetlin LM (`14m / 64m / 256m`, `W <= 4096`, `--bench-decode`).
- `prep_scaling_data.py` — Strictly disjoint multi-domain corpus + Set-A/B episode + `30M×3` continual dataset builder (`--download` supported).
- `train_transformer_scale.py` — Modern PyTorch CUDA Causal Transformer (`RMSNorm + SwiGLU + RoPE/ALiBi + SDPA + BF16 + Cosine AdamW + INT8 eval`).
- `bench_tf_decode_scale.c` & `bench_cold_dram.py` — Single-core cold-DRAM autoregressive decode latency suite (`FP32` and `BF16`).
- `probe_cb_scale.py` — Intrinsic & Set-B Type 0/1/2 oracle probe across `V = 8K / 16K / 32K`.
- `run_scaling_grid.sh` & `summarize_scaling.py` — Full desktop 3×3 scaling runner and Markdown slope report generator.
- `results_cb_scale_vm.json` & `results_vm/` — All VM pre-verification JSON logs and preview report.
