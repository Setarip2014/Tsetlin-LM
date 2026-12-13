# Tsetlin-LM v12 — Standalone Embedded C99 SRAM Engine (`249.17 KB`, Zero Floats, Zero Heap)

A standalone, zero-dependency C99/C++17 inference engine exporting the **`v12` Native Compact (`1.333` Val-12KB BPB / `41.2%` Top-1 / `58.3%` Top-3)** Tsetlin Language Model for **ESP32-S3** (internal SRAM or Flash DROM), ARM Cortex-M, RISC-V, and desktop CPUs.

## Exact Footprint & Hardware Audit

- **Zero floating-point instructions**: Audited via `gcc -O3 -std=c99 -Wall -Wextra -Werror -pedantic -mno-sse -mno-sse2 -mno-mmx -msoft-float` (`nm -u` confirms zero soft-float helpers and zero `malloc`/`calloc`/`realloc`/`free`).
- **Compiled Engine Code (`.text`)**: **`10,457 bytes` (`10.21 KB`)** (`0 B` `.data`, `0 B` `.bss`).
- **Static Model Footprint (`tsetlin_v12_weights_251kb.h`)**: **`255,148 bytes` (`249.17 KB`)** total:
  - Sparse `W` (`62,401` int8×4 weights in naturally aligned parallel `uint16_t col[]` + `int8_t val[]`): `187,203 B` (`182.82 KB`)
  - Anchored clause index (`499` direct `t1` LUT + `8,045` 31-bit keys in `256` radix buckets + `335` 49-bit `t4` keys + `uint16_t row_ptr`): `54,158 B` (`52.89 KB`)
  - Lossless Word-Boundary BPE-512 encoder & decoder tables (`472` merges + ASCII pool): `5,828 B` (`5.69 KB`)
  - Sparse `W_state` (`1,913` weights across `16` unsupervised discourse state bits): `5,773 B` (`5.64 KB`)
  - POS cluster LUT (`512 B`) + unsupervised latch LUT (`512 B`) + rare/non-stop bitmasks (`128 B`) + exact `int16_t` bias (`1,024 B`) + `w_echo[5]` (`10 B`): `2,186 B` (`2.13 KB`)
- **Mutable Runtime RAM (`tsetlin_v12_ctx_t` + stack)**: **`2,972 bytes` (`2.90 KB`)** total (`924 B` persistent context incl. `16 B` discourse latches & `128`-token ring buffer + `2,048 B` `int32_t scores[512]` stack scratch).

## Verified Parity & Bare-CPU Speed (`logs/v12_embedded_c99_verify.log`)

| Check / Metric | Result |
| :--- | :--- |
| **BPE-512 Encoder Parity** (`Val-12KB`, `12,000 B`) | **`0 / 4,042` mismatches (`100.000%` bit-exact)** |
| **Full Logit Parity** (`4,036 × 512` `int32` logits) | **`0 / 2,066,432` mismatches (`max_abs_diff = 0`, `100.000%` bit-exact)** |
| **Val-12KB Streaming Accuracy** | **`41.2%` Top-1 (`1,664/4,036`), `58.5%` Top-3** (`1.333` BPB) |
| **Bare-CPU Decode (`4,000` live toks, 1 core x86-64)** | **`2.10 µs/tok` = `477,244 tok/s` (`1,294.9 KB/s`, avg `2.78 B/tok`)** |
| **Zero-Float / Zero-Heap Audit** | **PASS (`0` FP instructions, `0` heap symbols)** |

*(Relative to the matched CPU controls on the same machine, the standalone C99 `v12` engine runs **`122×` faster** than Python `v12` (`256 µs/tok`), **`1,498×` faster** than `1,039.9 KB` FP32 Gated-DeltaNet (`3,146 µs/tok`), and **`2,532×` faster** than Ternary Gated-DeltaNet (`5,317 µs/tok`).)*

## Quick Start (Linux / macOS)

```bash
cd embedded_c99
make check-no-float   # Hard proof: 0 FP instructions & 0 malloc/free symbols
make bench            # 4,000-token CLOCK_MONOTONIC single-token decode benchmark
make demo             # Pure-integer GREEDY and INT-K4 story generation
./tsetlin_v12_cli --prompt "once upon a time, there was a little dragon named zorb." --k 4 --tokens 60
```

To re-export weights and re-run the `2,066,432`-logit bit-exact parity test from scratch:
```bash
python3 embedded_c99/export_v12_c99.py
make -C embedded_c99 verify
```

## Flashing onto ESP32-S3 (Real Hardware `tok/s` Benchmark)

### Option A — PlatformIO (1 command)
```bash
cd embedded_c99/esp32s3_benchmark
pio run -t upload -t monitor
```

### Option B — Arduino IDE
1. Copy `tsetlin_v12_sram.h`, `tsetlin_v12_sram.c`, and `tsetlin_v12_weights_251kb.h` into `embedded_c99/esp32s3_benchmark/`.
2. Open `esp32s3_benchmark.ino`, select **ESP32S3 Dev Module** (`240 MHz`), upload, and open Serial Monitor at `115200` baud.
3. Toggle `#define USE_INTERNAL_SRAM_WEIGHTS`:
   - `0` *(default)*: keeps `249.17 KB` weights in Flash DROM (cached via ESP32-S3 DCache), leaving `> 300 KB` free internal SRAM (only `2.90 KB` mutable SRAM used!).
   - `1`: pins the entire `249.17 KB` model inside ESP32-S3 internal SRAM via `DRAM_ATTR` for zero Flash cache misses!
4. The sketch prints `esp_timer_get_time()` measured **`µs/tok`**, **`tok/s`**, **`B/s`**, and `ESP.getFreeHeap()`, streams sample stories, and opens an interactive Serial prompt.
