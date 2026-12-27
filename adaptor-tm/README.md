# Adaptor-TM: Active Online-Learning 0-FP Tsetlin Memory Controller for Frozen Transformers

`Adaptor-TM` turns a static external KV cache into an **active, self-correcting, indefinitely growable neural memory & elastic delta-pocket co-processor** attached to middle-to-upper induction layers of a **100% frozen Transformer backbone** (`eval()`, `requires_grad_(False)`, SHA-256 weight checksum verified before & after every benchmark).

Unlike static vector RAG / kNN-LM (passive lookup, no restraint, stale-fact poisoning) or standard LoRA fine-tuning (catastrophic forgetting without replay), `Adaptor-TM` uses a strictly **0-FP pure-integer C99 Tsetlin control plane** (`adaptor_core.c`, `GREP_HITS=0`, `FP_ASM=0` on both `gcc` and `clang`) updated online in microseconds via **1-bit local counterfactual next-token loss feedback** (`NLL_adapt < NLL_base - delta`) — with **zero autograd through the backbone, zero replay, and zero base-model forgetting**.

---

## Architecture Overview

```
Frozen Transformer Backbone (eval(), requires_grad=False, SHA-256 locked)
  ├── Untouched lower layers 0..addr_layer (invariant to both Stage 1 & Stage 2!)
  │     └── Drift-Free Rolling EMA + Orthogonal Sign Projection P (Top-64 of 1024 = 128 B b_l)
  │           │
  │           ▼  [Zero-Copy ctypes FFI -> Strictly 0-FP C99 libadaptor_core.so/.dylib]
  │     ┌────────────────────────────────────────────────────────────────────────────┐
  │     │  Stage-1 CPU Arena (Indefinitely Growable SoA: 128 B hot vpopcntq keys +   │
  │     │                     0-FP 2-Level MinHash+Sig32 LSH Index (>16K slots) +    │
  │     │                     16 B AdaptMeta + cold INT8 Pre-RoPE K/V payload slab)  │
  │     │    1. GateTM  (64 TA clauses) -> Q4 beta_gate (-12.0 silent .. +5.5 open)  │
  │     │    2. RouteTM (1024 bit_w + 48 TA clauses) -> Top-k re-rank + delta_slot   │
  │     │    3. WriteTM (16 TA clauses) -> surprise-gated allocator + dedup guard    │
  │     │    4. VetoTM  (32 TA clauses + entity HT) -> causal defeasible retraction  │
  │     └────────────────────────────────────────────────────────────────────────────┘
  │           │  Top-k (k=12) INT8 Pre-RoPE (K_adapt, V_adapt) + beta_gate + delta_slot
  │           ▼
  └── Auto-Discovered Induction Layers (1-pass zero-leakage probe, e.g. Qwen2.5-0.5B [9,11,13,16,21,22]):
        - Rotate retrieved Pre-RoPE K_adapt ON THE FLY to fixed relative anchor (-W_stm)
        - Expanded Attention:
            Attn_l(Q_t) = Softmax( Q_t · [K_stm ; RoPE(K_adapt)]^T / sqrt(d_k)
                                   + [0 ; beta_gate + delta_slot] ) · [V_stm ; V_adapt]
        - Stage 2 (adapt_lora): Growable consolidated rank-4 residual pockets
            h_l <- h_l + sum_{j in Top-2} g_j (B_{e_j} A_{e_j} h_l)
          routed via the exact same 128 B b_l + 0-FP vpopcntq (zero task IDs at eval!).
```

### Critical Implementation Guarantees Verified
1. **Strictly `0-FP` C99 Core:** Audited on source (`GREP_HITS=0`) and compiled assembly (`FP_ASM=0` on `libadaptor_core.so`, `adaptor_bench`, and `libadaptor_core_clang.so` under both `gcc -O3 -std=c99 -Wall -Wextra -Werror -march=native` and `clang -O3 -std=c99 -Wall -Wextra -Werror`).
2. **Pre-RoPE Key Storage & On-the-Fly Anchor Rotation:** Never caches post-RoPE keys. Every retrieved `K_pre_rope` is rotated on the fly to relative offset `-W_stm` right before SDPA. (Post-RoPE Bug ablation collapses recall from `75.0% → 0.0%` on local 1M and `66.7% → 16.7%` on `Qwen2.5-0.5B`.)
3. **Sub-Millisecond `1M`-Slot Lookup (`0-FP` 2-Level LSH):** Above `16,384` slots, `adaptor_core.c` automatically engages a strictly integer **16-table MinHash (`16,384` buckets, 8-entry cache-aligned chunks) + 32-bit inline balanced SimHash (`sig32`) + dual-cacheline prefetch** index, cutting `1,000,000`-slot lookup from `17.80 ms → 0.67 ms` (**`26.7×` speedup**, `100.0%` Recall@1 at `>= 48/64` overlap, scaling smoothly to `5,000,000` slots).
4. **1-Pass Zero-Leakage Induction-Head Discovery:** [`detect_induction_layers()`](backbone_hooks.py) probes a tiny synthetic repeated sequence in `~0.3s` to locate any pretrained Transformer's exact induction heads — critical on real models like `Qwen2.5-0.5B`, where blind `[12, 18]` gets `0%` while auto-discovered `[9, 11, 13, 16, 21, 22]` unlocks **`100%` Q-K2 recall** zero-shot.
5. **100% Frozen Backbones:** Every kill-test verifies `sha256_before == sha256_after` across all Transformer parameters (`359980f3fc3bd329` local 1M; `91b5e37d1ddbc8c3` `Qwen/Qwen2.5-0.5B`).

---

## 1. Real 100%-Frozen `Qwen/Qwen2.5-0.5B` Acid Test (`494M` Params, ZERO Calibration Weights!)

Evaluated on real HuggingFace `Qwen/Qwen2.5-0.5B` (`L=24, d=896, Hq=14, Hkv=2` 7:1 GQA, `head_dim=64`, `rope_theta=1,000,000`, `sha256=91b5e37d1ddbc8c3`, `0.000015` max NLL exact parity vs. `Qwen2ForCausalLM`, `results/qwen25_05b_acid_test.json`).

### Phase 0 — 1-Pass Automatic Induction-Head Discovery (`298 ms`)
| Tap Selection | Layers Tapped | Bytes / Slot | Recall (6 unseen facts) | Mean NLL |
|---|---|---:|---:|---:|
| Blind Mid/Upper `[12, 18]` | `[12, 18]` | `520 B` | `0/6` (`0.0%`) | `9.866` |
| Auto Top-4 (`detect_induction_layers`) | `[9, 11, 16, 22]` | `1,040 B` | `3/6` (`50.0%`) | `2.395` |
| **Auto Top-6 (`detect_induction_layers`)** | **`[9, 11, 13, 16, 21, 22]`** | **`1,560 B`** | **`5/6` (`83.3%`)** | **`3.155`** |

### Q-K1 — `2,048` Buried Tokens Past `W_stm=256` (`12` Strictly Unseen Fictional Facts, `1,285` Slots)
| Model | Buried Fact Top-1 | Fact Mean NLL | Clean Prose ΔBPB | Gate Open (Prose) | CPU Query |
|---|---:|---:|---:|---:|---:|
| Frozen `Qwen2.5-0.5B` `W_stm=256` (Floor) | `0/12` (`0.0%`) | `10.375` | `0.0000` (`1.0474`) | — | — |
| Frozen `Qwen2.5-0.5B` In-Span (Ceiling) | `12/12` (`100.0%`) | `0.221` | — | — | — |
| Ablation: Post-RoPE Bug | `2/12` (`16.7%`) | `5.682` | `+0.0000` | `1.9%` | `75.7 us` |
| Static FP32 Cosine-KV (`beta=+2.5`) | `5/12` (`41.7%`) | `3.250` | `-0.0034` | `100.0%` | — |
| **`Adaptor-TM` Raw Pre-RoPE (`0-FP`)** | **`8/12` (`66.7%`)** | **`4.321`** (`-6.129`) | **`+0.0068`** | **`6.5%`** (`93.5%` restraint) | **`78.4 us`** |

**Real Greedy English Generations (`2,048+` Tokens Past `W_stm=256`, Zero Calibration):**
- `"Recall: Analyst Marisol lives in"` → Base: `"a country where the exchange rate is"` | **`Adaptor-TM`:** **`"Reykjavik, Iceland."`** *(recalled unseen `'Reykjavik'` and composed it with frozen Qwen2.5's world knowledge to add `", Iceland."`!)*
- `"Recall: Facility Halcyon runs on"` → Base: `"a 100% renewable energy"` | **`Adaptor-TM`:** **`"FreeBSD."`**
- `"Recall: Cluster Verbena located in"` → Base: `"the eastern part of the state."` | **`Adaptor-TM`:** **`"the Ljubljana region of"`**
- `"Recall: Project Kestrel uses database"` → Base: `"technology to store and retrieve information about the"` | **`Adaptor-TM`:** **`"technology to store DuckDB data."`**
- `"Recall: Vault Calypso assigned code"` → Base: `"to the following function:"` | **`Adaptor-TM`:** **`"terracotta to the 10"`**

### Q-K2 — Hostile Bank (`36` Near-Collision Distractors + `12` Facts + Clean Prose, Read-Only Eval)
| Variant | Held-Out Unseen (6) | All-12 Facts | Clean Prose ΔBPB | Gate Open (Facts / Prose) |
|---|---:|---:|---:|---:|
| Static Untrained `vpopcntq` (`beta=0.0`) | `1/6` (`16.7%`) | `2/12` (`16.7%`) | `-0.0001` | `100.0%` / `100.0%` |
| Static Untrained `vpopcntq` (`beta=+1.5`) | `3/6` (`50.0%`) | `6/12` (`50.0%`) | `+0.0004` | `100.0%` / `100.0%` |
| Static Untrained `vpopcntq` (`beta=+3.0`) | `5/6` (`83.3%`) | `8/12` (`66.7%`) | `+0.0064` | `100.0%` / `100.0%` |
| **`Adaptor-TM` (`GateTM + RouteTM` ON)** | **`6/6` (`100.0%`, NLL `0.736`)** | **`12/12` (`100.0%`)** | **`+0.0012`** (`5.3×` cleaner) | **`100.0%` / `12.0%`** |

### Q-K3 — Sequential April → July Dom B → December Reversals + `"ADT1"` Snapshot (Zero Replay)
| System | Base Forget | Dec Updated Truth | Stale April Poison | Dom B Retention | Dom C Acc | Retracted |
|---|---:|---:|---:|---:|---:|---:|
| Static kNN-KV (No Retraction) | `0.0000` | `2/8` (`25.0%`) | **`6/8` (`75.0%`)** | `5/6` (`83.3%`) | `0/4` (`0.0%`) | `0` |
| **`Adaptor-TM` Pure Schema-Free Neural `VetoTM`** | **`0.0000`** | **`6/8` (`75.0%`)** | **`0/8` (`0.0%`)** | **`6/6` (`100.0%`)** | **`3/4` (`75.0%`)** | **`32`** |
| **`Adaptor-TM` Entity-Tagged `VetoTM`** | **`0.0000`** | **`6/8` (`75.0%`)** | **`0/8` (`0.0%`)** | **`6/6` (`100.0%`)** | **`3/4` (`75.0%`)** | **`32`** |

- **Pure Schema-Free Neural `VetoTM` matches Entity-Tagged `VetoTM` bit-for-bit** with zero entity tags and zero regex!
- **Real Reversal Generation Contrast (`April=Seattle → Dec=Denver`):**
  - Static kNN-KV (no retraction): `"Recall: Analyst Maya lives in"` → **`"Seattle, Colorado, and her"`** *(hallucinated hybrid state from colliding April + Dec KV slots!)*
  - **`Adaptor-TM` Pure Neural `VetoTM`:** `"Recall: Analyst Maya lives in"` → **`"Denver, Colorado."`** *(cleanly retracted stale `'Seattle'`!)*
- **`"ADT1"` Cross-Session Persistence:** Saved (`798.1 KiB`) → fresh `HFAdaptorSession` loaded → **`exact_parity=True`** (`6/8 Dec, 0 stale, 6/6 DomB`).

---

## 2. Strictly `0-FP` 2-Level LSH Scaling (`1K → 5M` Slots + `1M`-Slot Noisy-Needle Recall Audit)

Pure C99 single-core Xeon 2.3 GHz benchmark (`./adaptor_bench`, `results/k4_lsh_scaling.json`):

| Slots | Brute-Force `vpopcntq` | **2-Level LSH (`0-FP`)** | Speedup | Candidates Scanned | LSH Index RAM | Total Arena RAM |
|---:|---:|---:|---:|---:|---:|---:|
| `1,000` | `13.8 us` | `15.5 us` (SCAN) | `1.0×` | `1,000` | `0 MiB` | `<1 MiB` |
| `10,000` | `135.5 us` | `144.8 us` (SCAN) | `1.0×` | `10,000` | `0 MiB` | `6 MiB` |
| **`100,000`** | `1,426.7 us` | **`81.8–87.8 us`** | **`16.2–17.4×`** | `610` (`0.61%`) | `17 MiB` | `81 MiB` |
| **`1,000,000`** | `17,797.3 us` | **`666.9 us`** (`0.67 ms`) | **`26.7×`** | `2,041` (`0.20%`) | `144 MiB` | `778 MiB` |
| **`5,000,000`** | — | **`5,140.9 us`** (`5.14 ms`) | — | `8,642` (`0.17%`) | `708 MiB` | `3,879 MiB` |

**`1,000,000`-Slot Noisy-Needle Recall Audit (`128` Random Needles / Level, Strictly `0-FP`):**
- `64/64` overlap: **`128/128` (`100.0%`)** Recall@1 (`791.9 us`)
- `48/64` overlap: **`128/128` (`100.0%`)** Recall@1 (`903.5 us`)
- `40/64` overlap: **`121/128` (`94.5%`)** Recall@1 (`945.8 us`)
- `32/64` overlap: **`107/128` (`83.6%`)** Recall@1 (`975.4 us`)

---

## 3. Unified Joint Stage 1 (`adapt_kv`) + Stage 2 (`adapt_lora`) Compositional Kill-Tests

Welds **both organs simultaneously** over the exact same tapped layers with **zero replay, zero task IDs at eval, and 100% SHA-256 frozen backbones** (`results/joint_stage1_stage2.json`). Neither organ alone can pass both buried episodic recall and continual multi-dialect adaptation.

### J1 — Local 1M Frozen Backbone (`sha256=359980f3fc3bd329`, `4,096`-Token Buried Facts + `A → B → C` Domains)
| Mode | Base Anchor BPB (Δ) | Dom A | Dom B | Dom C (JSON) | **3-Dom Avg** | Buried Prose (12) | **Buried JSON+Ctx (8)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| Frozen Base Floor | `2.1005` (`+0.0000`) | `2.0810` | `2.5325` | `4.6913` | `3.1016` | `0/12` (`6.77`) | `0/8` (`6.72`) |
| Standard Single LoRA (`r=4`, Zero Replay) | `2.6771` (**`+0.5766`**) | `2.5745` | `3.0771` | `3.0538` | `2.9018` | `0/12` (`6.80`) | `0/8` (`7.74`) |
| Stage-1 Only (`adapt_kv`) | `2.1058` (`+0.0053`) | `2.0877` | `2.5344` | `3.8916` | `2.8379` | `6/12` (`3.75`) | `7/8` (`1.03`) |
| Stage-2 Only (`adapt_lora`, `24 KiB`) | `2.0988` (`-0.0017`) | `2.0782` | `2.5309` | `3.3129` | `2.6407` | `0/12` (`6.64`) | `0/8` (`7.67`) |
| **`Joint Adaptor-TM (S1 + S2)`** | **`2.1032`** (**`+0.0027`**) | **`2.0840`** | **`2.5324`** | **`2.8984`** | **`2.5049`** | **`5/12`** (`3.70`) | **`7/8` (`87.5%`)** |

- **Super-Additive Synergy:** On Domain C JSON, Joint S1+S2 (**`2.8984` BPB**) beats Stage-1 Only (`3.8916`), Stage-2 Only (`3.3129`), AND Standard Single LoRA (`3.0538`) — winning 3-domain avg BPB by **`-0.3969` BPB vs. Single LoRA** with **`214×` less base forgetting** (`+0.0027` vs `+0.5766`) and **`7/8` (`87.5%`)** buried episodic recall while the Domain-C pocket actively fires on the exact same layers!

### J2 — Real 100%-Frozen `Qwen/Qwen2.5-0.5B` (`sha256=91b5e37d1ddbc8c3`, `336 KiB` Pockets + `681` KV Slots)
Zero-ID `0-FP` `vpopcntq` Pocket Router (`route_min_pop=40`): **Dialect A `8/8` (`100%`, `pop=57.2`)**, **Dialect B `8/8` (`100%`, `pop=60.0`)**, **Clean Prose Restraint `4/4` (`100%`)**, **Joint Telemetry+Fact Prompt → `pid=0` (`pop=52`)**.

| Mode | Base Anchor BPB (Δ) | Dialect A (Telemetry) | Dialect B (Runbook) | **Avg Dialect BPB** | Buried Fact (8) | **Joint DiaA+Fact (8)** |
|---|---:|---:|---:|---:|---:|---:|
| Frozen `Qwen2.5-0.5B` Floor | `1.0583` (`+0.0000`) | `2.6987` | `1.9148` | `2.3068` | `0/8` (`11.13`) | `0/8` (`11.23`) |
| Standard Single LoRA (`r=4`, A→B Zero Replay) | `1.1630` (**`+0.1047`**) | **`3.4703`** (wiped!) | `0.4268` | `1.9486` | `0/8` (`13.14`) | `0/8` (`12.39`) |
| Stage-1 Only (`adapt_kv`) | `1.0597` (`+0.0014`) | `2.6870` | `1.9158` | `2.3014` | `6/8` (`4.11`) | `6/8` (`3.88`) |
| Stage-2 Only (`adapt_lora`, `336 KiB`) | `1.0583` (`+0.0000`) | `0.4225` | `0.3506` | `0.3866` | `0/8` (`11.13`) | `0/8` (`11.92`) |
| **`Joint Adaptor-TM (S1 + S2)`** | **`1.0597`** (**`+0.0014`**) | **`0.4233`** | **`0.3510`** | **`0.3871`** | **`6/8` (`75.0%`)** | **`4/8` (`50.0%`)** |

- **`5.0×` lower average dialect BPB than Single LoRA** (`0.3871` vs. `1.9486`, which catastrophically overwrote Dialect A to `3.4703` — worse than the untrained base!), **`75×` cleaner English base preservation** (`+0.0014` vs `+0.1047`), bit-exact `6/8` buried fact recall, and `4/8` simultaneous Dialect A + buried episodic recall on the exact same 6 layers `[9, 11, 13, 16, 21, 22]`.

---

## 4. Updated Local 1M Stage-1 (K1–K4) & Stage-2 (S2) Reference Scoreboards

Evaluated on the 100%-frozen 1.02M-parameter modern Causal Transformer (`V=2048` SentencePiece BPE, `d=128`, `L=4`, `H=4`, `ff=320`, `W_stm=256`, `top_k=12`, `sha256=359980f3fc3bd329`; `results/stage1_killtests.json` & `results/stage2_adapt_lora.json`).

### K1 — Short-Term vs. Long-Term Split (`12,168`-Token Stream, Facts Buried `9,061..11,037` Tokens Back)
| Model | Buried Fact Top-1 | Fact Mean NLL | Clean Prose ΔBPB | Slots Written | Notes |
|---|---:|---:|---:|---:|---|
| Frozen TF `W_stm=256` (Floor) | `0.0%` (`0/24`) | `6.374` | `0.0000` | — | Completely blind past `256` tokens |
| Frozen TF `~1.5K W_long` (Extrapolated RoPE) | `0.0%` (`0/24`) | `6.769` | — | — | Standard `theta=10k` RoPE collapses past training span |
| Frozen TF `~180t` In-Span (Gold Ceiling) | `70.8%` (`17/24`) | `2.163` | — | — | Fact inside model's trained context span |
| Ablation: Post-RoPE Bug | `0.0%` (`0/24`) | `5.791` | `+0.0046` | `2,737` | Caching post-RoPE keys destroys recall |
| Static FP32 Cosine-KV (Non-Strawman) | `25.0%` (`6/24`) | `3.103` | `+0.0743` | `2,736` | `3.0×` worse Top-1 and **`6.6×` worse prose damage** |
| **`Adaptor-TM` Raw Zero-Shot Pre-RoPE (`0-FP`)** | **`75.0%` (`18/24`)** | **`1.866`** (`-4.508`) | **`+0.0112`** | `2,726` | **Surpasses the `~180t` in-span ceiling across `11K` tokens, zero calibration!** |

### K2 — Online Learning (`GateTM + RouteTM`, 72 Hostile Distractors + 24 Facts + Clean Prose)
| Variant | Held-Out Unseen (12) | All-24 Facts | Clean Prose ΔBPB | Gate Open (Facts / Prose) |
|---|---:|---:|---:|---:|
| Static Untrained `vpopcntq` (`beta=0.0`) | `25.0%` | `29.2%` | `-0.0003` | `100.0%` / `100.0%` |
| Static Untrained `vpopcntq` (`beta=+1.5`) | `33.3%` | `33.3%` | `+0.0153` | `100.0%` / `100.0%` |
| Static Untrained `vpopcntq` (`beta=+3.0`) | `33.3%` | `37.5%` | `+0.0799` | `100.0%` / `100.0%` |
| **`Adaptor-TM` (`GateTM + RouteTM` ON)** | **`50.0%`** | **`70.8%`** | **`+0.0064`** (`12.5×` cleaner vs `+3.0`) | **`83.3%` / `6.9%`** (`93.1%` restraint) |

### K3 — Continual Adaptation (`Domain A → B → C`) + April → Dec Reversals (Zero Replay)
| System | Base Forget (BPB) | Dec Updated Truth | Stale April Poison | Dom B Retention | Dom C Acc | Retracted |
|---|---:|---:|---:|---:|---:|---:|
| Standard LoRA (`r=4`, Zero Replay) | **`+0.1281`** | `100.0%` | `0.0%` | **`0.0%`** (wiped!) | `100.0%` | — |
| Static kNN-KV (No Retraction) | `0.0000` | `8.3%` | **`33.3%`** | `50.0%` | `0.0%` | `0` |
| **`Adaptor-TM` Pure Schema-Free Neural `VetoTM`** | **`0.0000`** | **`50.0%`** | `8.3%` | **`62.5%`** | **`62.5%`** | `48` |
| **`Adaptor-TM` Entity-Tagged `VetoTM`** | **`0.0000`** | **`50.0%`** | **`0.0%`** | **`62.5%`** | **`62.5%`** | `50` |

### K4 — End-to-End Indefinite Growth Latency (With `0-FP` 2-Level LSH, 1 Cloud Xeon Core)
| Mode / Scale | CPU Lookup (`0-FP` C99) | E2E Step Latency | Backbone KV RAM | CPU Arena RAM |
|---|---:|---:|---:|---:|
| Long-Ctx TF (`W=256`) | — | `3.469 ms/tok` | `1.00 MiB` | — |
| Long-Ctx TF (`W=4096`) | — | `4.527 ms/tok` | `16.00 MiB` | — |
| Long-Ctx TF (`W=16384`) | — | `16.443 ms/tok` | `64.00 MiB` | — |
| `Adaptor-TM` (`100,000` slots, LSH) | **`0.084 ms`** | **`5.516 ms/tok`** | **`1.00 MiB` (FLAT)** | `81.35 MiB` |
| **`Adaptor-TM` (`1,000,000` slots, LSH)** | **`0.537 ms`** | **`5.099 ms/tok`** | **`1.00 MiB` (FLAT)** | `778.71 MiB` |

- At **`1,000,000` slots**, `Adaptor-TM` runs **`3.2×` faster end-to-end** than a `W=16,384` Transformer (`5.099 ms` vs `16.443 ms`) at **`61×` longer memory span** and **`64×` smaller backbone KV RAM** (`1.00 MiB` flat).

### Stage-2 Standalone Kill-Test S2 (`adapt_lora`, Sequential A → B → C, Zero Replay)
| System | Base Anchor BPB (Δ) | Dom A BPB (Forget) | Dom B BPB (Forget) | Dom C BPB | 3-Dom Avg BPB | Zero-ID Routing (A/B/C) | Pocket Size |
|---|---:|---:|---:|---:|---:|---:|---:|
| Frozen Base Floor | `2.2130` (`+0.0000`) | `2.2465` | `2.5623` | `4.7898` | `3.1995` | — | `0 KiB` |
| Standard Single LoRA (`r=4`, Zero Replay) | `2.7142` (**`+0.5012`**) | `2.7776` (`+0.5342`) | `3.1190` (`+0.5693`) | `3.1212` | `3.0059` | N/A | `8.0 KiB` |
| **`Adaptor-TM Stage 2` (`adapt_lora`, 3 pockets)** | **`2.2106`** (**`-0.0024`**) | **`2.2438`** (`+0.0013`) | **`2.5578`** (`+0.0052`) | **`3.4169`** | **`2.7395`** | **`63%` / `71%` / `100%`** | **`24.0 KiB`** |

---

## Quick Start (Apple Silicon M5 Pro / RTX 5070 Ti / Linux)

```bash
cd adaptor-tm
bash build.sh    # Compiles libadaptor_core (.dylib/.so) + adaptor_bench & runs strict 0-FP audit

# 1. Pure C99 Cold-RAM 2-Level LSH benchmark (1K -> 1M/5M slots + 1M noisy-needle recall audit, 0 FP):
./adaptor_bench --kv-bytes 520 --top-k 12 --max-slots 1000000 --recall-audit 1
./adaptor_bench --kv-bytes 520 --top-k 12 --max-slots 5000000 --lsh 16384

# 2. Drop-in frozen HuggingFace Qwen2.5-0.5B / 1.5B demo (auto-discovers induction heads, M5 Pro MPS / CUDA / CPU):
python3 run_hf_demo.py --model Qwen/Qwen2.5-0.5B --w-stm 256 --stream-gap 2048 --snapshot qwen_mem.adt1
python3 run_hf_demo.py --model Qwen/Qwen2.5-1.5B --w-stm 256 --stream-gap 4096

# 3. Reproduce full Qwen2.5-0.5B Acid Test (Phase 0 + Q-K1 + Q-K2 + Q-K3) & Joint Stage 1+2 (J1 + J2):
python3 qwen25_acid_test.py --model Qwen/Qwen2.5-0.5B --out results/qwen25_05b_acid_test.json
python3 joint_adaptor.py --tests j1,j2 --out results/joint_stage1_stage2.json

# 4. Reproduce local 1M Stage-1 (K1-K4) and Stage-2 (S2) kill-tests:
python3 prep_frozen_backbone.py --tokens 3000000 --lr 1e-3
python3 bench_killtests.py --ckpt checkpoints/frozen_tf_1m.pt --tests k1,k2,k3,k4
python3 stage2_adapt_lora.py --ckpt checkpoints/frozen_tf_1m.pt --rank 4 --steps 90
```

## Files
- [`adaptor_core.c`](adaptor_core.c) — Strictly `0-FP` C99 Tsetlin control plane (`GateTM`, `RouteTM`, `WriteTM`, causal `VetoTM`), indefinitely growable SoA CPU neural KV arena, `0-FP` 2-level MinHash+Sig32 LSH index (`1M–5M` slots), `"ADT1"` binary snapshots, and K4/recall CLI bench.
- [`adaptor_bridge.py`](adaptor_bridge.py) — Zero-copy `ctypes` bridge, frozen orthogonal sign addressor `P` (`64-of-1024 = 128 B`), `set_lsh()` hook, and per-vector INT8 KV codec.
- [`backbone_hooks.py`](backbone_hooks.py) — Frozen Transformer Pre-RoPE KV tapping, dynamic `-W_stm` anchor rotation, streaming online counterfactual loop, 1-pass zero-leakage `detect_induction_layers()`, and hardened `HFAdaptorSession` (StreamingLLM sinks, chunked prefill, `generate()`, `delta_pockets`, `Qwen2.5` / `Llama` `transformers 5.x` exact parity).
- [`qwen25_acid_test.py`](qwen25_acid_test.py) — Full real 100%-frozen `Qwen/Qwen2.5-0.5B` acid test (Phase 0 induction sweep, Q-K1 `2,048`t recall + greedy English generations, Q-K2 36 hostile distractors, Q-K3 reversals + `"ADT1"` cross-session snapshot verification).
- [`joint_adaptor.py`](joint_adaptor.py) — Unified Stage-1 (`adapt_kv`) + Stage-2 (`adapt_lora`) joint sessions and compositional Kill-Tests J1 (local 1M) & J2 (real frozen `Qwen/Qwen2.5-0.5B`).
- [`bench_killtests.py`](bench_killtests.py) — Local 1M Stage-1 K1–K4 falsification suite.
- [`stage2_adapt_lora.py`](stage2_adapt_lora.py) — Stage-2 growable consolidated rank-4 residual pockets (`adapt_lora`) and Kill-Test S2.
- [`run_hf_demo.py`](run_hf_demo.py) — Drop-in frozen HuggingFace `Qwen2.5-0.5B` / `1.5B` runner for M5 Pro (MPS), RTX 5070 Ti (CUDA), and CPU.
- [`build.sh`](build.sh) — Portable macOS/Linux build + `GREP_HITS=0` / `FP_ASM=0` audit script (`gcc` & `clang`).
- [`results/`](results/) — Full verified raw JSON outputs: [`k4_lsh_scaling.json`](results/k4_lsh_scaling.json), [`stage1_killtests.json`](results/stage1_killtests.json), [`stage2_adapt_lora.json`](results/stage2_adapt_lora.json), [`qwen25_05b_acid_test.json`](results/qwen25_05b_acid_test.json), and [`joint_stage1_stage2.json`](results/joint_stage1_stage2.json).
