# M5 Pro 1M-Parameter Showdown (`m5-1m-showdown/`)

Fast, self-contained **1M-parameter head-to-head chat showdown** built for **Apple Silicon (M5 Pro)** and Linux, comparing our strictly **0-FP** `comp_tm_chat.c` (**v2**: Tiled ALiBi-Attention + ReLU-Clause + Tied Full-Softmax + Consolidated `AssocNG` Hybrid) directly against a modern **1M-parameter Causal Transformer** on a clean, **zero-TinyStories** conversational English corpus (`V = 2,048` lossless BPE, zero `<unk>`).

---

## 1. Quick Start on Your MacBook (Apple Silicon M5 Pro)

```bash
cd Tsetlin-LM/m5-1m-showdown
git pull origin main

# Ensure Python deps are installed (PyTorch with MPS, PyArrow, SentencePiece, NumPy):
pip install torch numpy pyarrow sentencepiece

# One-command full run (~3–5 min on M5 Pro):
#   - If you already ran v1, this automatically detects the old checkpoint,
#     upgrades ONLY comp_tm_chat to v2 (~2–4 min on 18 M5 Pro cores),
#     and reuses your existing data/ and 1M Transformer checkpoint!
#   - Use FORCE_TM=1 to retrain only Tsetlin v2, or FORCE=1 for a full fresh run.
bash run_m5_showdown.sh
```

Want a faster 10M-token pass first?
```bash
TRAIN_TOKENS=10000000 FORCE_TM=1 bash run_m5_showdown.sh
```

Already trained and just want to jump back into the side-by-side chat arena?
```bash
python3 arena.py
```

Inside the chat arena, try **`/teach`** to watch live zero-forgetting continual learning side-by-side:
```text
/teach What is the secret launch code? => The secret launch code is Falcon-94.
What is the secret launch code?
/reset
hi
```

---

## 2. Exact 1M-Parameter Parity (`V = 2,048` Lossless Byte-Fallback BPE)

Why `V = 2,048`? At 1M parameters, a `V = 16,384` vocabulary burns the entire parameter budget on embeddings alone. A lossless `V = 2,048` SentencePiece BPE (`2^11`, byte fallback = zero `<unk>`, plus `<|user|>`, `<|assistant|>`, `<|end|>`) leaves ~75% of the budget for actual computation:

| Property | **1M 0-FP Tsetlin Hybrid v2 (`comp_tm_chat.c`)** | **1M Modern Transformer (`train_tf_1m.py`)** |
|---|---|---|
| **Trainable Parameters** | **986,624 (`0.987M`)** | **1,016,960 (`1.017M`)** |
| **Weight Footprint** | **2.01 MiB** (`int16` dense + 65K `AssocNG`, compact `CTM3` ckpt) | **1.94 MiB** (BF16) / **3.88 MiB** (FP32) |
| **Architecture** | `L=4, D=128, H=4, ff=384, W_att=128/256`: Strictly 0-FP Pre-Norm Multi-Head ALiBi Attention + ReLU-Clause MLP (`T=64 + P=64` tiled `4×4` `int16` GEMMs), Tied Full-Vocab Q16 Softmax (`C_E2` LUT), Unbiased Stochastic FedAvg (`sync=2048`), Residual-Decoupled 4-way `AssocNG` + Zero-Task-ID Online Synaptic Consolidation + Surgical `cnt=31` `/teach` | `L=4, d=128, H=4, ff=320`: RMSNorm + SwiGLU + RoPE + FlashAttention/SDPA + tied input/output embeddings + incremental KV-cache + Cosine AdamW (`batch=32, lr=3e-3`) |
| **Floating-Point Ops** | **0 FP** (`GREP_HITS = 0`, `FP_ASM = 0` on both `gcc` and `clang`) | Standard FP32 / BF16 (`mps` / `cuda` / `cpu`) |
| **Context Extrapolation** | **Zero drift (`+0.0000`)** via fixed linear integer ALiBi slopes (`h_lim`) | RoPE degrades strongly past training `W=256` (`+0.8232` at 20M) |

---

## 3. Pure-Chat Corpus (Zero TinyStories, Zero Code/Essay Slop)

Built automatically by `prep_chat_1m.py` from four clean open English dialogue sources:
- `HuggingFaceTB/smoltalk` — `everyday-conversations` (natural multi-turn casual chat)
- `OpenAssistant/oasst1` — top-ranked English human conversation threads
- `databricks/databricks-dolly-15k` — concise factual & general Q&A
- `HuggingFaceTB/smoltalk` — filtered conversational `smol-magpie-ultra` (`information-seeking`, `advice-seeking`, `brainstorming`, `planning`; creative-writing workshop slop, code blocks, LaTeX, and long numbered essay walls stripped)

Disjoint splits:
- **Main Chat (`20M` train / `200K` held-out val)** — Chinchilla-optimal `20` tokens/param for 1M models, zero `<unk>`
- **Zero-Replay Continual Track (`2M` Domain A Everyday Chat → `2M` Domain B Factual Q&A)** — measures forgetting vs. plasticity with zero replay buffer and zero task IDs

---

## 4. VM Verification Benchmarks (4-Core Linux CPU VM, 2M-Token Showdown)

Before pushing, v2 was verified end-to-end against both unchanged v1 and the 1M PyTorch Transformer on identical `data/` splits:

### A. Does Training Unchanged v1 Longer Fix Its PPL Floor?
| Unchanged v1 (`comp_tm_chat` v1) Run | Total Tokens Seen | Held-Out `W=256` BPB | Token PPL |
|---|---:|---:|---:|
| `1M × 1 ep` (4t VM) | 1M | `1.8112` | `67.23` |
| `1M × 2 ep` (4t VM) | 2M | `1.7421` | `57.26` |
| `2M × 1 ep` (4t VM) | 2M | `1.7326` | `56.02` |
| `1M × 4 ep` (4t VM) | 4M | `1.6966` | `51.52` |
| `4M × 1 ep` (4t VM) | 4M | `1.6942` | `51.24` |
| `20M × 1 ep` (M5 Pro 18t) | 20M | `1.6386` | `45.05` |

Training v1 longer shows steep diminishing returns (`-0.07 → -0.04 → -0.025` per doubling), flattening near a `~1.58–1.60` BPB structural ceiling caused by its 1-layer lag-8 context and 11-level binary tree.

### B. Option 1 Breakthrough: `comp_tm_chat.c` v2 vs. 1M Transformer at 2M Tokens (4-Core VM)
- **Zero-FP & Apple Silicon Portability Audits:**
  - `gcc -O3 -std=c99 -Wall -Wextra -Werror -Wmaybe-uninitialized` and `clang -O3 -std=c99 -Wall -Wextra -Werror -DUSE_PORTABLE_BARRIER` both pass with **zero warnings**.
  - `GREP_HITS = 0`, `FP_ASM = 0` on both `gcc` and `clang` builds; built-in macOS `pthread_barrier_t` shim verified deadlock-free under 4 threads.
  - Compact `CTM3` checkpoint verified bit-exact on reload (`2.1M` on disk).
- **Held-Out Chat Quality (`2M` train, `200K` val, `W=256 → W=1024`):**
  - **`1M 0-FP Tsetlin Hybrid v2` (`0.987M` params):** **`1.6740` → `1.6740` BPB** (`PPL 48.88`, **`+0.0000` 4× drift**; pure dense `use-assoc=0`: **`1.6685` BPB / `PPL 48.27`**) — beats v1 at 2M (`1.7326`) by `-0.0586` BPB and crushes the 1M PyTorch Transformer at 2M (`1.9105 / 1.9451`, `PPL 84.68 / 91.77`) by **`-0.2365` / `-0.2711` BPB**!
  - Live `2M` chat (`You> hi`): **0-FP v2 (`2.1 ms`)** replies `"Hi! How can I help you today?"`, whereas **1M FP32 Transformer (`197 ms`)** still outputs gibberish at 2M tokens.
- **Idle 1-Core CPU Decode Speed (exact full-vocab `V=2048` argmax, 1 VM core):**
  - `W_att = 256` (exact ALiBi `h_lim`): **`164.8–179.1 µs/tok`** (`5,580–6,070 tok/s`) on 1 VM core (`112.6–124.9 µs/tok` at `W_att = 128`). Slower than v1's `7–9 µs` tree because it evaluates `L=4` full attention + full `V=2048` softmax, yet still ~**10×–15× faster** than M5 Pro 1-core CPU Transformer (`539–726 µs`) and ~**40×+ faster** than MPS single-token decode (`~2,000 µs`) once compiled natively on Apple Silicon M5 Pro!
- **Zero-Replay Continual Learning (`1M/domain`, Everyday Chat → Factual Q&A, Zero Task IDs):**
  - **`1M 0-FP Tsetlin Hybrid v2` (`cons=1`):** Dom A `1.6318 → 1.7336` (`+0.1018`), Dom B `2.0408`, **2-Dom Avg `1.8872` BPB**.
  - `1M Transformer (AdamW)`: Dom A `1.9498 → 1.9042`, Dom B `1.9368`, **2-Dom Avg `1.9205` BPB** (Tsetlin v2 wins 2-Dom Avg by `-0.0333` BPB and Dom A by `-0.1706` BPB).
- **Live Surgical `/teach` (`What is the secret launch code? => The secret launch code is Falcon-94.`):**
  - `1M 0-FP Tsetlin Hybrid v2`: learned in **`7 µs` (`0.007 ms`)**, recalled `"The secret launch code is Falcon-94."` verbatim in `3.3 ms`, and preserved `"hi"` → `"Hi! How can I help you today?"` with **0% forgetting**.

---

## 5. Files in `m5-1m-showdown/`

- `comp_tm_chat.c` — Portable Apple Silicon/Linux strictly 0-FP `~0.99M`-param v2 hybrid chat LM (`L=4` ALiBi attention + ReLU MLP + tied Q16 full softmax + consolidated `AssocNG` + surgical `/teach`).
- `cb_build_1m.c` — Legacy v1 0-FP codebook builder (kept for reference; no longer required by v2).
- `prep_chat_1m.py` — Pure-chat zero-TinyStories `V = 2,048` lossless BPE corpus & continual split builder.
- `train_tf_1m.py` — Modern `~1.02M`-param PyTorch MPS/CUDA/CPU Transformer with KV-cache decode bench & continual track.
- `arena.py` — Side-by-side live chat REPL, live `/teach` continual learning demo, and Markdown report generator.
- `run_m5_showdown.sh` — One-command macOS M5 Pro & Linux end-to-end runner (with automatic v1 → v2 checkpoint upgrade).
