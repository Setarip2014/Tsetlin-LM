# Adaptor-TM: Active Online-Learning 0-FP Tsetlin Memory Controller for Frozen Transformers

`Adaptor-TM` turns a static external KV cache into an **active, self-correcting, indefinitely growable neural memory & elastic delta-pocket co-processor** attached to middle-to-upper layers of a **100% frozen Transformer backbone** (`eval()`, `requires_grad_(False)`, SHA-256 weight checksum verified before & after every benchmark).

Unlike static vector RAG / kNN-LM (passive lookup, no restraint, stale-fact poisoning) or standard LoRA fine-tuning (catastrophic forgetting without replay), `Adaptor-TM` uses a strictly **0-FP pure-integer C99 Tsetlin control plane** (`adaptor_core.c`, `GREP_HITS=0`, `FP_ASM=0` on both `gcc` and `clang`) updated online in microseconds via **1-bit local counterfactual next-token loss feedback** (`NLL_adapt < NLL_base - delta`) — with **zero autograd through the backbone, zero replay, and zero base-model forgetting**.

---

## Architecture Overview

```
Frozen Transformer Backbone (eval(), requires_grad=False, SHA-256 locked)
  ├── Lower layers 0..tap0-1  (untouched -> invariant coordinate stream h_tap0)
  │     └── Drift-Free Rolling EMA + Orthogonal Sign Projection P (Top-64 of 1024 = 128 B b_l)
  │           │
  │           ▼  [Zero-Copy ctypes FFI -> Strictly 0-FP C99 libadaptor_core.so/.dylib]
  │     ┌────────────────────────────────────────────────────────────────────────────┐
  │     │  Stage-1 CPU Arena (Indefinitely Growable SoA: 128 B hot vpopcntq index +  │
  │     │                     16 B AdaptMeta + cold INT8 Pre-RoPE K/V payload slab)  │
  │     │    1. GateTM  (64 TA clauses) -> Q4 beta_gate (-12.0 silent .. +5.5 open)  │
  │     │    2. RouteTM (1024 bit_w + 48 TA clauses) -> Top-k re-rank + delta_slot   │
  │     │    3. WriteTM (16 TA clauses) -> surprise-gated allocator + dedup guard    │
  │     │    4. VetoTM  (24 TA clauses + entity HT) -> defeasible slot retraction    │
  │     └────────────────────────────────────────────────────────────────────────────┘
  │           │  Top-k (k=12) INT8 Pre-RoPE (K_adapt, V_adapt) + beta_gate + delta_slot
  │           ▼
  └── Tapped layers l in {1, 2} (4L) or {L//2, 3L//4} (Qwen2.5 / Llama):
        - Rotate retrieved Pre-RoPE K_adapt ON THE FLY to fixed relative anchor (-W_stm)
        - Expanded Attention:
            Attn_l(Q_t) = Softmax( Q_t · [K_stm ; RoPE(K_adapt)]^T / sqrt(d_k)
                                   + [0 ; beta_gate + delta_slot] ) · [V_stm ; V_adapt]
        - Stage 2 (adapt_lora): Growable consolidated rank-4 residual pockets
            h_l <- h_l + sum_{j in Top-2} g_j (B_{e_j} A_{e_j} h_l)
          routed via the exact same 128 B b_l + 0-FP vpopcntq (zero task IDs at eval!).
```

### Critical Implementation Guarantees Verified
1. **Strictly `0-FP` C99 Core:** Audited on source (`GREP_HITS=0`) and compiled assembly (`FP_ASM=0` on both `gcc -O3 -std=c99 -Wall -Wextra -Werror -march=native` and `clang -O3 -std=c99 -Wall -Wextra -Werror`).
2. **Pre-RoPE Key Storage & On-the-Fly Anchor Rotation:** Never caches post-RoPE keys. Every retrieved `K_pre_rope` is rotated on the fly to relative offset `-W_stm` right before SDPA. (Verified in K1's Post-RoPE Bug ablation: caching post-RoPE keys collapses recall from `54.2%` to **`0.0%`** and NLL from `3.115` to `6.053`.)
3. **100% Frozen Backbone:** Every kill-test verifies `sha256_before == sha256_after` (`359980f3fc3bd329`) across all Transformer parameters.

---

## Stage-1 Kill-Test Scoreboard (`adapt_kv`, Raw Zero-Shot Pre-RoPE — ZERO Calibration Weights!)

Evaluated on a 100%-frozen 1.02M-parameter modern Causal Transformer (`V=2048` SentencePiece BPE, `d=128`, `L=4`, `H=4`, `ff=320`, RMSNorm + SwiGLU + RoPE `theta=10000`, `W_stm=256`, `top_k=12`) with strictly unseen facts/entities (`results/stage1_killtests.json`).

### K1 — Short-Term vs. Long-Term Split (`12,168`-Token Stream, Facts Buried `9,061..11,037` Tokens Back, `W_stm=256`)

| Model | Buried Fact Top-1 | Fact Mean NLL | Clean Prose ΔBPB | Slots Written | Notes |
|---|---:|---:|---:|---:|---|
| Frozen TF `W_stm=256` (Floor) | `0.0%` (`0/24`) | `6.380` | `0.0000` | — | Completely blind past `256` tokens |
| Frozen TF `~1.5K W_long` (Extrapolated RoPE) | `0.0%` (`0/24`) | `6.769` | — | — | Standard `theta=10k` RoPE collapses past training span |
| Frozen TF `~180t` In-Span (Gold Ceiling) | `70.8%` (`17/24`) | `2.163` | — | — | Fact inside model's trained context span |
| Ablation: Post-RoPE Bug | `0.0%` (`0/24`) | `6.053` | `+0.0017` | `2,727` | Caching post-RoPE keys destroys recall (`-0.12` vs `-3.27` nats) |
| Static FP32 Cosine-KV (Non-Strawman) | `25.0%` (`6/24`) | `3.103` | `+0.0743` | `2,736` | `2.2×` worse Top-1 and **`6.0×` worse prose damage** |
| **`Adaptor-TM` Raw Zero-Shot Pre-RoPE (`0-FP`)** | **`54.2%` (`13/24`)** | **`3.115`** (`-3.265`) | **`+0.0123`** | `2,721` | **Recovers `76.5%` of in-span ceiling across `11K` tokens, zero calibration weights!** |

> **Honest Note on Calibration Fallback:** Because Raw Zero-Shot Pre-RoPE (`54.2%`) already exceeded the `75%`-of-ceiling gate (`53.1%`) with individual matched facts hitting **`0.04–0.17` NLL** (`-6.9` to `-9.85` nats drops!), the optional one-time `(W_K^ext, W_V^ext)` calibration fallback in `backbone_hooks.py` was not even needed (still included cleanly for deeper/noisy backbones if ever needed).

### K2 — Does Tsetlin Online Learning (`GateTM + RouteTM`) Actually Help?
Hostile bank with **72 near-collision template distractors** + **24 true facts** + **1,500 held-out clean English prose tokens** (strictly read-only eval after 1-bit counterfactual learning on `facts[0:12]` + disjoint prose; `facts[12:24]` and eval prose are strictly held out):

| Variant | Held-Out Unseen Acc (12) | All-24 Fact Acc | Clean Prose ΔBPB | Gate Open (Facts / Prose) |
|---|---:|---:|---:|---:|
| Static Untrained `vpopcntq` (`beta=0.0`) | `25.0%` | `29.2%` | `-0.0004` | `100.0%` / `100.0%` |
| Static Untrained `vpopcntq` (`beta=+1.5`) | `25.0%` | `29.2%` | `+0.0152` | `100.0%` / `100.0%` |
| Static Untrained `vpopcntq` (`beta=+3.0`) | `25.0%` | `33.3%` | `+0.0793` | `100.0%` / `100.0%` |
| **`Adaptor-TM` (`GateTM + RouteTM` ON)** | **`58.3%`** (`2.3×`) | **`79.2%`** (`19/24`) | **`+0.0192`** (`4.1×` cleaner vs `+3.0`) | **`100.0%` / `22.8%`** |

- Online-learned `GateTM + RouteTM` delivers **`2.3×` higher held-out unseen recall** and **`79.2%` all-24 recall** (surpassing the `70.8%` in-span ceiling!) while keeping `GateTM` shut (`beta=-12.0`) on **`77.2%` of clean prose**.

### K3 — Continual Adaptation (`Domain A → B → C`) + April → Dec Fact Reversals (Zero Replay)

| System | Base Anchor Forgetting (BPB) | Dec Updated Truth | Stale April Poisoning | Dom B Retention | Dom C Acc | Retracted Slots |
|---|---:|---:|---:|---:|---:|---:|
| Standard LoRA (`r=4`, Zero Replay) | **`+0.1183`** (forgot!) | `91.7%` | `0.0%` | **`0.0%`** (wiped!) | `50.0%` | — |
| Static kNN-KV (No Retraction) | `0.0000` | `8.3%` | **`33.3%`** (poisoned!) | `50.0%` | `0.0%` | `0` |
| **`Adaptor-TM` Pure Schema-Free Neural `VetoTM`** | **`0.0000`** | `33.3%` | **`0.0%`** | **`62.5%`** | `37.5%` | `42` |
| **`Adaptor-TM` Entity-Tagged `VetoTM`** | **`0.0000`** | **`58.3%`** | **`0.0%`** | **`62.5%`** | `37.5%` | `43` |

- Zero base-model forgetting (`0.0000` BPB vs LoRA `+0.1183`), **`0.0%` stale April poisoning** even with **pure schema-free neural `VetoTM`** (zero entity tags, zero regex — retracting stale slots purely from `top1_pop >= 48` exact-trigger contradiction!), and **`62.5%` Domain B retention** vs LoRA's complete `0.0%` wipeout.

### K4 — Indefinite Growth Latency (`1K → 10K → 100K → 1M` Slots on 1 Cloud Xeon Core)

| Mode / Scale | CPU Lookup (`0-FP` C99) | E2E Step Latency | Backbone KV RAM | CPU Arena RAM (Hot Index) |
|---|---:|---:|---:|---:|
| Long-Ctx TF (`W=256`) | — | `3.538 ms/tok` | `1.00 MiB` | — |
| Long-Ctx TF (`W=4096`) | — | `8.411 ms/tok` | `16.00 MiB` | — |
| Long-Ctx TF (`W=8192`) | — | `12.867 ms/tok` | `32.00 MiB` | — |
| Long-Ctx TF (`W=16384`) | — | `28.720 ms/tok` | `64.00 MiB` | — |
| `Adaptor-TM` (`1,000` slots) | `0.062 ms` | `5.891 ms/tok` | **`1.00 MiB` (FLAT)** | `0.63 MiB` (`0.12 MiB`) |
| `Adaptor-TM` (`10,000` slots) | `0.195 ms` | `5.228 ms/tok` | **`1.00 MiB` (FLAT)** | `6.34 MiB` (`1.23 MiB`) |
| **`Adaptor-TM` (`100,000` slots)** | **`1.648 ms`** | **`7.037 ms/tok`** | **`1.00 MiB` (FLAT)** | `63.42 MiB` (`12.30 MiB`) |
| **`Adaptor-TM` (`1,000,000` slots)** | `16.571 ms` | **`22.679 ms/tok`** | **`1.00 MiB` (FLAT)** | `634.19 MiB` (`123.02 MiB`) |

- Passes `< 1–2 ms/step` at `100K` slots (`1.648 ms`) on a single 2.3 GHz Xeon core, runs **`4.1×` faster** than `W=16384` Transformer decode at `100K` slots (and still faster even at **`1,000,000` slots** — `61×` more history at `64×` smaller backbone KV RAM!).

---

## Stage-2 Kill-Test S2 (`adapt_lora` — Growable Sparse Delta-Weight Pockets)

Built after Stage 1 cleared K1–K4. Sequential **Domain A (Everyday Advice) → Domain B (Academic Q&A) → Domain C (Structured JSON/API Logs)** with **zero replay, zero base-weight updates, and zero task IDs at evaluation** (`results/stage2_adapt_lora.json`):

| System | Base Anchor BPB (Δ) | Domain A BPB (Forget) | Domain B BPB (Forget) | Domain C BPB | 3-Dom Avg BPB | Zero-ID Routing Acc (A / B / C) | Pocket Size |
|---|---:|---:|---:|---:|---:|---:|---:|
| Frozen Base Floor | `2.2130` (`+0.0000`) | `2.2465` | `2.5623` | `4.7898` | `3.1995` | — | `0 KiB` |
| Standard Single LoRA (`r=4`, Zero Replay) | `2.7142` (**`+0.5012`**) | `2.7776` (**`+0.5342`**) | `3.1190` (**`+0.5693`**) | `3.1212` | `3.0059` | N/A | `8.0 KiB` |
| **`Adaptor-TM Stage 2` (`adapt_lora`, 3 pockets)** | **`2.2106`** (**`-0.0024`**) | **`2.2438`** (**`+0.0013`**) | **`2.5578`** (**`+0.0052`**) | **`3.4169`** | **`2.7395`** (`-0.2664` vs LoRA!) | **`63%` / `71%` / `100%`** | **`24.0 KiB`** |

- Slashes Base Anchor forgetting from **`+0.5012` → `-0.0024` BPB**, Domain A forgetting **`411×`** (`+0.5342` → `+0.0013`), and Domain B forgetting **`109×`** (`+0.5693` → `+0.0052`), winning 3-domain average BPB by **`-0.2664` BPB** at identical wall time (`15.4s` vs `15.5s`).

---

## Quick Start (Apple Silicon M5 Pro / RTX 5070 Ti / Linux)

```bash
cd adaptor-tm
bash build.sh    # Compiles libadaptor_core (.dylib/.so) + adaptor_bench & runs strict 0-FP audit

# 1. Pure C99 Cold-RAM K4 benchmark (1K -> 1M slots, 0 FP):
./adaptor_bench --kv-bytes 520 --top-k 12 --max-slots 1000000

# 2. Run on a real 100% frozen HuggingFace Qwen2.5-0.5B / 1.5B (M5 Pro MPS or RTX 5070 Ti CUDA):
python3 run_hf_demo.py --model Qwen/Qwen2.5-0.5B --w-stm 256 --stream-gap 2048 --snapshot qwen_mem.adt1
python3 run_hf_demo.py --model Qwen/Qwen2.5-1.5B --w-stm 256 --stream-gap 4096

# 3. Reproduce full Stage-1 (K1-K4) and Stage-2 (S2) kill-tests on local frozen PyTorch backbone:
python3 prep_frozen_backbone.py --tokens 3000000 --lr 1e-3
python3 bench_killtests.py --ckpt checkpoints/frozen_tf_1m.pt --tests k1,k2,k3,k4
python3 stage2_adapt_lora.py --ckpt checkpoints/frozen_tf_1m.pt --rank 4 --steps 90
```

## Files
- [`adaptor_core.c`](adaptor_core.c) — Strictly `0-FP` C99 Tsetlin control plane (`GateTM`, `RouteTM`, `WriteTM`, `VetoTM`), indefinitely growable SoA CPU neural KV arena, `"ADT1"` binary snapshots, and K4 CLI bench.
- [`adaptor_bridge.py`](adaptor_bridge.py) — Zero-copy `ctypes` bridge, frozen orthogonal sign addressor `P` (`64-of-1024 = 128 B`), and per-vector INT8 KV codec.
- [`backbone_hooks.py`](backbone_hooks.py) — Frozen Transformer Pre-RoPE KV tapping, dynamic `-W_stm` anchor rotation, streaming online counterfactual loop, optional `(W_K^ext, W_V^ext)` calibration fallback, and `HFAdaptorSession` for `Qwen2.5` / `Llama`.
- [`bench_killtests.py`](bench_killtests.py) — Stage-1 K1–K4 falsification suite vs. Frozen Floor/Ceiling, Post-RoPE Bug, Static Cosine-KV, Standard LoRA, and Static kNN-KV.
- [`stage2_adapt_lora.py`](stage2_adapt_lora.py) — Stage-2 growable consolidated rank-4 residual pockets (`adapt_lora`) and Kill-Test S2 vs. Standard Single LoRA.
- [`run_hf_demo.py`](run_hf_demo.py) — Drop-in frozen HuggingFace `Qwen2.5-0.5B` / `1.5B` runner for M5 Pro (MPS) and RTX 5070 Ti (CUDA).
- [`prep_frozen_backbone.py`](prep_frozen_backbone.py) — Local frozen Transformer backbone pretrainer.
- [`build.sh`](build.sh) — Portable macOS/Linux build + `GREP_HITS=0` / `FP_ASM=0` audit script.
- [`results/stage1_killtests.json`](results/stage1_killtests.json) & [`results/stage2_adapt_lora.json`](results/stage2_adapt_lora.json) — Full raw verified JSON benchmark outputs.
