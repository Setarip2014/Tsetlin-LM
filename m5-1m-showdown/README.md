# M5 Pro 1M-Parameter Showdown (`m5-1m-showdown/`)

Fast, self-contained **1M-parameter head-to-head chat showdown** built for **Apple Silicon (M5 Pro)** and Linux, comparing our latest strictly **0-FP** Path A Compositional Tsetlin LM directly against a modern **1M-parameter Causal Transformer** on a clean, **zero-TinyStories** conversational English corpus (`V = 2,048` lossless BPE, zero `<unk>`).

---

## 1. Quick Start on Your MacBook (Apple Silicon M5 Pro)

```bash
cd Tsetlin-LM/m5-1m-showdown
git pull origin main

# Ensure Python deps are installed (PyTorch with MPS, PyArrow, SentencePiece, NumPy):
pip install torch numpy pyarrow sentencepiece

# One-command full run (~3–5 min on M5 Pro):
#   1. Compiles cb_build_1m & comp_tm_chat natively for arm64 + runs 0-FP assembly audit
#   2. Downloads & builds 20M-token clean pure-chat V=2048 BPE corpus (zero TinyStories)
#   3. Trains 1M Tsetlin (0-FP, all CPU cores) & 1M Transformer (PyTorch MPS GPU)
#   4. Benchmarks held-out W=256 & W=1024 BPB/PPL, 1-core CPU & MPS decode speed,
#      and zero-replay continual learning (Everyday Chat -> Factual Q&A)
#   5. Writes results/M5_SHOWDOWN_REPORT.md + launches live side-by-side Chat Arena!
bash run_m5_showdown.sh
```

Want an even faster ~2-minute pass first?
```bash
TRAIN_TOKENS=10000000 bash run_m5_showdown.sh
```

Already trained and just want to jump back into the side-by-side chat arena?
```bash
python3 arena.py
```

Inside the chat arena, try **`/teach`** to watch live continual learning side-by-side:
```text
/teach What is my dog's name? => Your dog's name is Pixel.
What is my dog's name?
/reset
hi
```

---

## 2. Exact 1M-Parameter Parity (`V = 2,048` Lossless Byte-Fallback BPE)

Why `V = 2,048`? At 1M parameters, a `V = 16,384` vocabulary burns the entire parameter budget on embeddings alone. A lossless `V = 2,048` SentencePiece BPE (`2^11`, byte fallback = zero `<unk>`, plus `<|user|>`, `<|assistant|>`, `<|end|>`) leaves ~75% of the budget for actual computation:

| Property | **1M Tsetlin (`comp_tm_chat.c`)** | **1M Modern Transformer (`train_tf_1m.py`)** |
|---|---|---|
| **Trainable Parameters** | **991,591 (`0.992M`)** | **1,016,960 (`1.017M`)** |
| **Weight Footprint** | **2.02 MiB** (`int16` + 128 KiB codebook) | **1.94 MiB** (BF16) / **3.88 MiB** (FP32) |
| **Architecture** | `D=112, d_core=384`, 512B `C_RSQRT` LUT, Odd-Symmetric 0-FP AdamW, Pre-Norm ReLU Core + Monarch `M_mix`, 11-level concept-sorted semantic tree (`dot >> 9`), residual-decoupled `NC`/`NC_SKIP` + 3-scale cache, 8-register consolidation | `d=128, L=4, H=4, ff=320`, RMSNorm + SwiGLU + RoPE + FlashAttention/SDPA + tied input/output embeddings + incremental KV-cache + Cosine AdamW (`batch=32, lr=3e-3`) |
| **Floating-Point Ops** | **0 FP** (`GREP_HITS = 0`, `FP_ASM = 0`) | Standard FP32 / BF16 (`mps` / `cuda` / `cpu`) |
| **Decoding** | Exact 0-FP A* best-first Top-K/argmax over all 2,048 tokens + integer `C_E2` temperature softmax | Full-vocab KV-cache Top-K/temperature softmax |

---

## 3. Pure-Chat Corpus (Zero TinyStories, Zero Code/Essay Slop)

Built automatically by `prep_chat_1m.py` from four clean open English dialogue sources:
- `HuggingFaceTB/smoltalk` — `everyday-conversations` (natural multi-turn casual chat)
- `OpenAssistant/oasst1` — top-ranked English human conversation threads
- `databricks/databricks-dolly-15k` — concise factual & general Q&A
- `HuggingFaceTB/smoltalk` — filtered conversational `smol-magpie-ultra` (`information-seeking`, `advice-seeking`, `brainstorming`, `planning`; creative-writing workshop slop, code blocks, LaTeX, and long numbered essay walls stripped)

Disjoint splits:
- **Main Chat (`20M` train / `200K` held-out val)** — Chinchilla-optimal `20` tokens/param for 1M models, zero `<unk>`
- **Zero-Replay Continual Track (`2M` Domain A Everyday Chat → `2M` Domain B Factual Q&A)** — measures forgetting vs. plasticity with zero replay buffer

---

## 4. Pre-Launch Verification Results (4-Core Linux CPU VM, 2M-Token Smoke)

Before pushing, every binary, portability shim, and script was verified end-to-end on a 4-core CPU VM:

- **Zero-FP & Apple Silicon Portability Audits:**
  - `gcc -O3 -std=c99 -Wall -Wextra -Werror -Wmaybe-uninitialized` and `clang -O3 -std=c99 -Wall -Wextra -Werror -DUSE_PORTABLE_BARRIER` both pass with **zero warnings**.
  - `GREP_HITS = 0`, `FP_ASM = 0` on both `gcc` and `clang` builds.
  - Built-in macOS `pthread_barrier_t` mutex+condvar shim verified deadlock-free under 4 threads (`clang -DUSE_PORTABLE_BARRIER`).
  - Exact **Gate 0**: `11.0000` bits/tok (`log2(2048)`) at initialization.
- **2M-Token Smoke Showdown (10% of the full 20M M5 Pro budget):**
  - **Held-Out Chat BPB (`W=256 → W=1024`):**
    - `1M Tsetlin (0-FP)`: **`1.8489` → `1.8501` BPB** (`+0.0012` 4× context drift, `80.4s` on 4 VM cores)
    - `1M Transformer (CPU)`: `2.0324` → `2.0865` BPB (`+0.0541` 4× RoPE drift — `45×` larger drift, `173.8s`)
  - **Idle 1-Core CPU Decode Speed (exact full-vocab argmax):**
    - `1M Tsetlin (0-FP)`: **`26.3 µs/tok` (`38,000 tok/s`)** at both `W=256` and `W=1024` (and `23.6 µs/tok` tree-walk)
    - `1M Transformer (KV-Cache, 1-core CPU)`: `3,614 µs/tok` (`277 tok/s`) @ `W=256`, `4,657 µs/tok` (`215 tok/s`) @ `W=1024` → **Tsetlin is `137×–177×` faster on 1 CPU core**
  - **Live `/teach` Continual Learning Test (`What is my dog's name? => Your dog's name is Pixel.`):**
    - `1M Tsetlin (0-FP consolidated)`: learned in `159 ms`, recalled `"Your dog's name is Pixel."` verbatim in `12.3 ms`, and stayed fluent on `"hi"` after `/reset` with zero `"Pixel"` bleed.
    - `1M Transformer (16 AdamW steps)`: recalled `"Your dog's name is Pixel."` verbatim, then collapsed to `<empty>` on `"hi"` due to catastrophic forgetting.

*(Note: At 20M tokens on your M5 Pro MPS GPU, the 1M Transformer will train 10× further than this 2M-token CPU smoke test and become genuinely fluent—making the full 20M-token comparison on your MacBook the true test!)*

---

## 5. Files in `m5-1m-showdown/`

- `comp_tm_chat.c` — Portable Apple Silicon/Linux 0-FP `~0.99M`-param compositional Tsetlin chat LM (`--save`, `--load`, `--serve`, `--continual`, `--bench-decode`, exact A* Top-K).
- `cb_build_1m.c` — Portable 0-FP empirical-rank BPE concept codebook builder (`< 1s` for 20M tokens).
- `prep_chat_1m.py` — Pure-chat zero-TinyStories `V = 2,048` lossless BPE corpus & continual split builder.
- `train_tf_1m.py` — Modern `~1.02M`-param PyTorch MPS/CUDA/CPU Transformer with KV-cache decode bench & continual track.
- `arena.py` — Side-by-side live chat REPL, live `/teach` continual learning demo, and Markdown report generator.
- `run_m5_showdown.sh` — One-command macOS M5 Pro & Linux end-to-end runner.
