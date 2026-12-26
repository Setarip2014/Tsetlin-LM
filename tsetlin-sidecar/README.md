# Tsetlin Sidecar Suite (`tsetlin-sidecar/`) — Play A + Play B Co-Processors for Any LLM

Instead of trying to replace a dense Transformer as a standalone general LM, this suite pairs the **empirically proven strengths of strictly 0-FP Tsetlin Machines** (`GREP_HITS = 0`, `FP_ASM = 0` on both Apple Silicon `arm64` and Linux `x86_64`) directly alongside **local Qwen, Muse, Llama (MLX / Ollama / HuggingFace / llama.cpp), or frontier API models** on idle CPU cores with **zero GPU/VRAM contention**:

- **Play A (`playA_memd/`):** **Persistent Episodic Memory, Defeasible K-Tick Blackboard & Streaming `HardVetoTM` Daemon** — solves Vector RAG stale-fact poisoning (April vs. December updates), runs 2-hop `vpopcntq` chaining over `1M` turns in `122 MiB` RAM with zero extra LLM calls, and intercepts contradictions & degeneration loops in microseconds.
- **Play B (`playB_spec/`):** **64–256 MiB Online-Adaptive CPU Speculative Drafter** — runs on 1 idle CPU core (`6–32 µs/step`, `< 0.05 ms` for `K = 6` tokens ahead), supports any `uint32_t` vocab up to `1M` tokens (Qwen2.5/Qwen3 `151K`, Llama-3 `128K`, Muse), adapts online across your codebase & sessions with consolidation, and delivers **100% lossless identical output** to the target LLM.

---

## 1. Quick Build (Apple Silicon M5 Pro & Linux)

```bash
cd Tsetlin-LM/tsetlin-sidecar
git pull origin main
bash build_all.sh
```

`build_all.sh` compiles all C99 binaries with `-O3 -std=c99 -Wall -Wextra -Werror` (`clang -mcpu=native` on macOS, `gcc -march=native` on Linux) and automatically runs a strict **0-FP assembly audit** (`otool -tV` on macOS arm64, `objdump -d` on Linux x86_64) verifying **`FP_ASM = 0`**.

---

## 2. Play A: Persistent Episodic Memory & Defeasible State Daemon (`playA_memd/`)

Fuses three verified pure-integer organs inside a single zero-dependency C99 daemon (`tm_memd.c`):
1. **Wall 2.5 + Wall 3 (`128 B` Reflective SimHash + `vpopcntq`):** Packs every turn into `128 B` (`64-of-1024` bits; `1M` episodes = `122.1 MiB`), optionally loads any `cb_*_m1024*.bin` codebook for zero-overlap synonym recall + open-vocab char-trigram fallback for unseen proper nouns/code symbols, and executes hardware `POPCNT` **1-hop + 2-hop associative chaining** (`K = 2` + IOR) without burning an extra LLM call.
2. **Pillar 1 + Gate 3 (Defeasible Retraction + `K=8` Horn Closure):** Learned pure-Tsetlin `MemBinderTM` (`int8_t` TA states) classifies state updates, ownership transfers, retractions, dependencies, and `FORBID` rules. Functional updates (e.g., *"In April I live in Seattle"* → *"In December I moved to Denver"*) mark superseded Blackboard tuples **and** their episodic bitboard slots `RETRACTED` (preventing stale RAG poisoning while preserving full `HISTORY` audit trails), and recompute derived facts via pure-Tsetlin `RuleTM`.
3. **Pillar 3 (Streaming `HardVetoTM` Watchdog):** Pure-Tsetlin `HardVetoTM` (`32` clauses × `16` features) inspects streamed LLM sentences and vetoes stale-fact hallucinations, direct/derived contradictions, `FORBID` policy violations, exact 4-gram loops, and 1024-bit SimHash paraphrase attractor loops—while exempting valid historical contrasts (*"Previously we used PostgreSQL before switching to SQLite"*).

### Run Play A Benchmarks
```bash
cd playA_memd
python3 bench_playA.py
```

### Use Play A Live with Local Qwen / Muse / Ollama / MLX / Any OpenAI-Compatible API
```bash
# Live chat harness with Ollama (e.g. Qwen2.5 / Qwen3) + persistent disk snapshot:
python3 llm_bridge.py \
  --base-url http://localhost:11434/v1 \
  --model qwen2.5:7b \
  --snapshot my_memory.mem1

# With mlx_lm.server or llama-server (plus optional 120M Reflective SimHash codebook):
python3 llm_bridge.py \
  --base-url http://localhost:8080/v1 \
  --model local-model \
  --codebook ../../scaling-kit/data/v16384/cb_120m_m1024_w0_a1.bin \
  --vocab ../../scaling-kit/data/v16384/vocab.txt \
  --snapshot my_memory.mem1

# Or expose as a local FastAPI HTTP memory microservice for any agent / IDE harness:
python3 llm_bridge.py --http-port 8765 --snapshot my_memory.mem1
```

### Verified VM Results (`playA_memd/results_playA_vm.json`)

| Benchmark | `tm_memd` (0-FP C99) | Cosine Vector RAG | Recency Cosine RAG |
|---|---:|---:|---:|
| **A1. April→Dec Defeasible Updates (`100` histories) — Top-1 Truth** | **100.0%** (`112.8 µs`) | 12.0% (`171.5 µs`) | 50.0% |
| **A1. Stale Retracted-Fact Poisoning Rate** | **0.0%** | 100.0% | 100.0% |
| **A2. 2-Hop Chaining + Defeasible Transfer (`60` eps, 0 extra LLM calls)** | **80.0%** | 6.7% *(1-pass)* | — |
| **A3. Streaming `HardVetoTM` Watchdog (Precision / Recall / F1)** | **100.0% / 92.9% / 96.3%** (`0` FP, `163.7 µs/sent`) | — | — |
| **A4. 100K Episodes Cold-RAM Footprint & 1-Hop / 2-Hop Scan** | **12.2 MiB** · **0.76 ms** / **1.52 ms** | 146.5 MiB (`12×`) · 5.59 ms (`7.4×` slower) | — |
| **A4. 1,000,000 Episodes Cold-RAM Footprint & 1-Hop / 2-Hop Scan** | **122.1 MiB** · **14.08 ms** / **28.17 ms** | 1.43 GiB (`384d`, `12×`) / 5.72 GiB (`1536d`, `48×`) | — |
| **Binary `.mem1` Disk Snapshot Persistence** | **PASS** | — | — |

---

## 3. Play B: Online-Adaptive CPU Speculative Drafter (`playB_spec/`)

Zero-copy `ctypes` shared library (`libtm_drafter.{dylib,so}`, strictly `0-FP`, `FP_ASM = 0`) implementing:
- **Packed 64-bit 4-way consolidated sparse banks (`16–256 MiB`):** Parallel `__builtin_prefetch` across **9 simultaneous context orders** (`1..6`-gram, 2 structural skip-grams `(t-3, t-1)` / `(t-4, t-2, t-1)`, and Dual-Key File/Module Register MoE `(reg_id, t-2, t-1)`), supporting any `uint32_t` vocabulary up to `1,048,575` tokens.
- **Rolling 64-bit File/Module Context Bitboard + Pure-Tsetlin Register Disambiguator (`int8_t` TA states):** Separates cross-file/cross-language conventions (C99 vs. Python vs. JSON) with zero task IDs and TA-maturity consolidation (`consolidate = 1`).
- **Integrated Prompt-Window Suffix Specialist + Adaptive Q16 Confidence Horizon:** Matches or beats C-speed Prompt Lookup Decoding (PLD) on in-prompt copies while keeping high acceptance on unseen cross-file & cross-session continuations where PLD drops near `1.1×`.

### Run the 3-Way Speculative Benchmark on Your M5 Pro or RTX 5070 Ti
```bash
cd playB_spec

# 1. Fast standalone VM/CPU 3-way test (no downloads needed):
python3 bench_spec_3way.py --backend vm --mib 64 --k-max 6

# 2. Apple Silicon M5 Pro GPU with real Qwen2.5-Coder / Qwen3 / Muse via MLX:
pip install mlx-lm
python3 bench_spec_3way.py --backend mlx --model mlx-community/Qwen2.5-Coder-7B-Instruct-4bit --mib 64 --k-max 6

# 3. PyTorch MPS / RTX 5070 Ti CUDA with real HuggingFace Qwen / Muse:
pip install transformers accelerate
python3 bench_spec_3way.py --backend hf --model Qwen/Qwen2.5-Coder-3B-Instruct --mib 64 --k-max 6
```

### Verified VM Results (`playB_spec/results_playB_vm.json`)

#### Track B2 — Real Codebase Cross-File & Cross-Session Adaptation (`Tsetlin-LM/` C99 + Python, Read-Only Zero-Leakage Eval)
Ingested `39` past C99 files (`968,329` tokens in `2.27s` on 1 CPU core), then evaluated read-only on `13` **unseen** C99 files and unseen Python files (`K = 6`):

| Workload | C-Speed PLD (Baseline) | **64 MiB 0-FP Tsetlin Drafter (1 CPU Core)** | Gain over PLD |
|---|---:|---:|---:|
| **Cross-File Unseen C99 (`48t` prompt)** | `alpha = 1.10×` (11.9% acc) | **`alpha = 1.60×`** (16.7% acc, **`30.3 µs/step`**) | **`+45%` tok/step** |
| **In-Prompt C99 (`512t` prompt — PLD home turf)** | `alpha = 1.32×` (14.8% acc) | **`alpha = 1.90×`** (22.0% acc, `174.7 µs/step`) | **`+44%` tok/step** |
| **Cross-File Unseen Python (`48t` prompt)** | `alpha = 1.11×` (13.9% acc) | **`alpha = 1.98×`** (25.7% acc, **`32.2 µs/step`**) | **`+78%` tok/step** |
| **Continual C99 Retention After Full Python Repo** | — | **`1.60× → 1.66×` (`+0.06`, 0% forgetting)** · `.tmd1` Save/Load **PASS** | — |

#### Track B1 — Live End-to-End 3-Way Speculative Decoding (`11M` PyTorch Code Transformer, `100%` Exact Lossless Token Parity = `True`)
| Arm | Throughput (`tok/s`) | Mean Tokens / Verify (`alpha`) | Acceptance Rate | Wall-Clock Speedup | CPU Draft Time |
|---|---:|---:|---:|---:|---:|
| **1. Unassisted Target LLM** | 141.5 tok/s | 1.00× | — | `1.00×` | 0 µs |
| **2. + C-Speed PLD (baseline)** | 543.4 tok/s | 5.57× | 87.7% | `3.84×` | 113.2 µs |
| **3. + 64 MiB 0-FP Tsetlin (1 CPU core)** | **584.1 tok/s** | **6.10×** | **95.3%** | **`4.13×`** | 121.0 µs |

*(Honest note: Track B1's small 80-step VM Transformer is repetitive so both PLD and Tsetlin achieve very high `alpha`; Track B2 on real ground-truth unseen code is the realistic non-inflated cross-file signal—run `--backend mlx` or `--backend hf` on your M5 Pro / RTX 5070 Ti for real Qwen/Muse wall-clock speedups!)*

#### Track B3 — Cold-DRAM 1-Core CPU Draft Latency Audit
| Memory Tier | Actual Footprint | Online Ingest | Draft `K ~ 4.7` Tokens (Total / Per-Tok) |
|---|---:|---:|---:|
| `16 MiB` | `10.5 MiB` | `0.69 µs/tok` | **`6 µs/call`** (`1 µs/tok`) |
| `64 MiB` | `40.5 MiB` | `1.04 µs/tok` | **`6 µs/call`** (`1 µs/tok`) |
| `256 MiB` | `160.5 MiB` | `8.71 µs/tok` | **`7 µs/call`** (`1 µs/tok`) |
