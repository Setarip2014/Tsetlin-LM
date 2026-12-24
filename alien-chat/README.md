# Alien-Chat (`V = 8192`, `41.96 MiB`, `0 FP`, `0 Backprop`)

A pure-integer, pure-Tsetlin **`V = 8192`** multi-domain English + conversational + story + reasoning language model and interactive C99 REPL (`alien_chat`), trained on a **50M-token multi-domain corpus** (`100M` token-steps / 2 epochs) with **zero floating-point operations** (`0` FP source keywords, `0` FP CPU instructions in `objdump -d`) and **zero backpropagation / Adam / BPTT**.

## Architecture (`v12.2`: `43,998,076 B` = `41.96 MiB`)

| Component | File | Footprint | Role |
| :--- | :--- | :---: | :--- |
| **Layer 1 Dual-Key MoE (`B = 128`)** | `hd_tm_chat.c` | `41,680,896 B` (`39.75 MiB`) | Frequency-striped `(tok_lag0, tok_lag1)` routing (`2 × 128` buckets × `1,024` clauses, `L = 16`, `d0..4` `int8`, `d5..8` `int4`) with **v12.2 Clean Turn-Provenance Routing** (isolating `<\|thought\|> -> <\|assistant\|>` from `<\|user\|> -> <\|assistant\|>` and replacing constant `<0x0A>` at turn boundaries with exact provenance + prompt-end punctuation `?`/`!`/`.`) and **Zero-Noise `BK_PAIR_ATOPIC` Bank 2** (replacing noisy `decay_sh = 4` slow bundle with crisp causal `HV[topic_tok]`) |
| **Always-On Shared Base Trunk** | `hd_tm_chat.c` | `162,816 B` (`159.0 KiB`) | `1,024` always-on clauses preventing `B = 128` bucket starvation on rare contexts |
| **3-Tier Factored Leaf Pool (`d9..12`)** | `hd_tm_chat.c` | `1,990,144 B` (`1.90 MiB`) | `512` `SemFreq` leaf subtrees (`d9..12`, `V = 8192`) with sparse `int4` leaf clauses |
| **Layer 2 Crisp Critic + `W=512` POPCNT + EntityBB + PromptBank** | `hd_tm_chat.c`, `../hd-tm/stream_bb_dyn.h` | `162,816 B` + `728 B` + `624 B` + `52 B` | `1,024` crisp `tol = 0` clauses over L1 thermometer + `W = 32` Bloom + `W = 512` POPCNT retrieval + open-slot `DynEntityBB` + turn-provenance/topic bits + 4-head subtree-gated bitwise induction (`52 B`) + **Chat-Scoped Hysteretic-Deadzone `PromptBank` (`624 B`, `[-6, +16]`, readout `w > 0`)** |
| **Pure-C BPE-8192 Codec** | `bpe_codec.h` | `158,015 B` (data) | Zero-Python, zero-FP SentencePiece BPE-8192 encoder/decoder (`4/4` exact encode + decode parity vs `sentencepiece`) |
| **Exact Q32 Top-16 Tree Beam + Rollout-Veto Critics** | `hd_tm_chat.c`, `alien_chat.c` | `3,840 B` | Exact pure-integer Q32 Top-16 tree beam (`chat_topk_beam`) + Min-P sampling eliminating rare-subword subtree traps, paired with `FluencyVetoTM` (`1.5 KiB`), `BBVetoTM` (`0.75 KiB`), `pkw_hits` prompt grounding, and Typical-Set excess-NLL chat rollout search (`M = 16`, `H = 8`) |
| **Gate-3 Defeasible Blackboard + Veto-BFS Co-Processor** | `nl_blackboard.h` | `35,592 B` | Open-slot (`16` anonymous slots) syntax binder + 4 Horn `RuleTM`s (`K = 8` ticks) + per-action `G3VetoTM` (`1,024/1,024` exact truth table) + microsecond Veto-BFS planner |

## Hard-Constraint Verification (Gate 0 — `results_chat_gate0.json`, `results_v122_gate0.json`)

- **Zero Floating Point (`FP = 0`):** `0` regex hits for `\b(float|double|exp|log|tanh|sqrt)\b` across `hd_tm_chat.c`, `alien_chat.c`, `bpe_codec.h`, `nl_blackboard.h`, `../hd-tm/hd_luts.h`, and `../hd-tm/stream_bb_dyn.h`; **`0` FP CPU instructions** in `objdump -d hd_tm_chat` and `objdump -d alien_chat` (both compile cleanly with `-Wall -Wextra -Werror`).
- **True Cross-Entropy Scoring:** `pq = (y == 1) ? q : (4096 - q)` at every depth `d0..12`. Untrained `B = 128` Val-Mix BPB = **`3.384703`** (exact 13-bit uniform CE, strictly above Unigram `2.6370`).
- **Bit-Exact `T = 4` Bucket-Sharded Determinism + Checkpoint Save/Reload:** Verified identical `LOSS_Q32`, `TURN0_LOSS_Q32`, and FNV-1a `WEIGHT_HASH` across repeated 4-thread runs and checkpoint save/reload (`results_v122_gate0.json`, `det_ok: true`).
- **Pure-C BPE-8192 Parity:** `4/4` exact encode and `4/4` exact decode match against Python `sentencepiece`.

## 50M-Token Multi-Domain Corpus (`prep_chat_corpus.py`, `data/data_meta.json`)

| Domain | Sources | Train Tokens | Held-Out Val Tokens | Val Uniform | Val Unigram | Val Bigram (Dirichlet) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Chat (36%)** | `smoltalk/everyday-conversations`, `databricks-dolly-15k`, `oasst1` (EN), `smol-magpie-ultra` | `18.0M` | `50,000` (`190.5 KB`) | `3.4123` | `2.6798` | `1.8257` |
| **Educational (28%)** | `cosmopedia-100k` | `14.0M` | `50,000` (`222.5 KB`) | `2.9217` | `2.4834` | `1.7529` |
| **Stories (24%)** | `TinyStoriesV2-GPT4` | `12.0M` | `50,000` (`192.1 KB`) | `3.3841` | `2.4467` | `1.4911` |
| **Reasoning (12%)** | Deterministic multi-hop spatial, defeasible give/drop, corridor collapse, locked-door planning, identity (100% OOD entity split on Val) | `6.0M` | `50,000` (`163.1 KB`) | `3.9844` | `3.0202` | `2.1142` |
| **Mixed Total** | Shuffled document-level stream (`<\|user\|>`, `<\|thought\|>`, `<\|assistant\|>`, `<\|end\|>`) | **`50,000,000`** | **`200,000`** (`768.2 KB`) | `3.3847` | `2.6370` | `1.7870` |

## Gate 1 Ablations (`1M × 2 ep`, `B = 64`, `T = 4` — `results_v121_gate1.json`, `results_v122_gate1*.json`)

Root-cause corpus analysis revealed that `100%` (`188,672 / 188,672`) of `<|assistant|>` turns are preceded by `<0x0A>`, and `63,073` `<|thought|>...\n<|assistant|>` turns ending in `.\n` outnumbered `<|user|>` prompts ending in `.` (`24,331`) by `2.6×`. Systematic Gate 1 ablations isolated what works vs. what overfits:

| Arm (`1M × 2 ep`, `B = 64`) | `val_mix` | `val_chat` | `TURN0` (`bpt`) | `val_edu` | `val_story` | `val_reason` | `1c us/tok` | Key Finding |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `g1v12_base_v11` (Baseline) | `1.9430` | `2.0558` | `6.3228` | `2.2456` | `1.6758` | `1.7130` | `59.73` | Baseline `v11` |
| `g1v12_route_only` (8192-card HV routing) | `1.9587` | `2.0708` | `6.5403` | `2.2544` | `1.6936` | `1.7360` | `59.87` | High-cardinality HVs starve Bank 0/1 |
| `g1v121_route_tb2` (Surgical + `BK_PAIR_ATOPIC`) | `1.9442` | `2.0583` | `6.4097` | `2.2391` | `1.6849` | `1.7137` | `55.32` | `-4.41 us/tok` dropping slow bundle |
| `g1v122_route_tb2` (Clean provenance + `ATOPIC`) | `1.9332` | `2.0645` | `6.2282` | `2.2448` | `1.6822` | `1.6497` | `55.00` | Preserving `?`/`!`/`.` + isolating `<\|thought\|>` wins |
| `g1v122_topic_s2` (+ `2.5 MiB` `w_topic`/`w_turn0`) | `1.9643` | `2.0816` | `6.3620` | `2.2702` | `1.6779` | `1.7461` | `57.13` | Dense `V×511` keyword table overfits sparse docs |
| **`g1v122_champ_1m`** (Clean provenance + `ATOPIC` + chat-scoped deadzone `PromptBank`) | **`1.9323`** (`-0.0107`) | `2.0595` | **`6.1672`** (`-0.1556`) | `2.2490` | `1.6791` | **`1.6493`** (`-0.0637`) | **`57.54`** | Deadzone `[-6,+16]` eliminates `d0..3` reflecting bias; `0/78` untouched on `edu`/`story` |

## 50M-Token (`100M` Token-Step) Learning Curve: `v11` vs `v12.2` (`B = 128`, `41.96 MiB`, `T = 4`)

Resumable `12.5M`-token chunks (`results_v12_50m_B128_*.json`), final checkpoint `ckpt_alien_chat_v12_B128_42M.bin` (hash `0x8282952fc6b300c7`):

| Cumulative Steps | Anneal (`w_shift`) | `v11` Val-Mix | **`v12.2` Val-Mix** | `Δ (v12.2 - v11)` | `v12.2` `TURN0` (`bpt`) | `v12.2` `Pol1` | `v12.2` `4c tok/s` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `12.5M` | `ep1` (`0`) | `1.8126` | **`1.8024`** | `-0.0102` | `5.7029` | `46.5` | `29,907` |
| `25.0M` | `ep1` (`0`) | `1.7802` | **`1.7762`** | `-0.0039` | `5.5986` | `68.6` | `20,073`* |
| `37.5M` | `ep1` (`0`) | `1.7711` | **`1.7605`** | `-0.0106` | `5.5358` | `83.1` | `30,034` |
| `50.0M` | `ep1` (`0`) | `1.7770` | **`1.7682`** | `-0.0088` | `5.5809` | `91.3` | `30,339` |
| `62.5M` | `ep2` (`1`) | `1.7715` | **`1.7519`** | `-0.0196` | `5.4638` | `94.0` | `37,852` |
| `75.0M` | `ep2` (`1`) | `1.7750` | **`1.7590`** | `-0.0160` | `5.5211` | `96.2` | `38,883` |
| `87.5M` | `ep3` (`2`) | `1.7739` | **`1.7562`** | `-0.0178` | `5.4232` | `96.7` | `46,506` |
| **`100.0M`** | **`ep4` (`3`)** | `1.7596` | **`1.7482`** | **`-0.0114`** | **`5.4915`** | **`96.9`** | **`50,205`** |

*\*Chunk 2 overlapped briefly with a timed-out wrapper process; verified exact checkpoint hash `0x111ee2863490913f`.*

## Final Per-Domain Held-Out Val BPB (`results_v12_50m_final_domains.json` vs `v11`, Solo Core 0)

| Held-Out Split | `v11` BPB | **`v12.2` BPB** | `Δ vs v11` | `v12.2` L1 | `v12.2` L2+BB+PKW Δ | Bigram | Δ vs Bigram | `v12.2` `1c us/tok` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`mix` (200K)** | `1.7596` | **`1.7482`** | **`-0.0114`** | `1.7860` | `-0.0377` | `1.7870` | **`-0.0388`** | `61.82` |
| **`story` (50K)** | `1.4362` | **`1.4311`** | **`-0.0051`** | `1.4582` | `-0.0271` | `1.4911` | **`-0.0600`** | `60.61` |
| **`reason` (50K OOD)** | `1.8135` | **`1.7444`** | **`-0.0691`** | `1.9202` | **`-0.1758`** | `2.1142` | **`-0.3698`** | **`57.04`** (`-14.6 us`) |
| **`chat` (50K)** | `1.8225` | `1.8295` | `+0.0070` | `1.8253` | `+0.0041` | `1.8257` | `+0.0038` | `62.48` (`TURN0 5.4807`) |
| **`edu` (50K)** | `1.9452` | `1.9546` | `+0.0094` | `1.9364` | `+0.0182` | `1.7529` | `+0.2017` | `64.59` |

## Interactive Generation, Grounding & Reasoning Benchmarks (`results_alien_chat_v12_bench.txt`, Solo Core 0)

### Benchmark A — 40 Held-Out `V = 8192` Stories (`48` Generated Tokens, `M = 16`, Solo Core)

| Decode Mode | NLL (`b/tok`) | `Rep-3` | `AnyDrift` | `Ungrounded` | `Pronoun Clash` | `KeepNam` | Solo-Core `tok/s` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v11 Rollout_Unified_BB (Ancestral)` | `1.915` | `1.35%` | `7/40` | `6` | `2` | `58.8%` (`20/34`) | `279` |
| `v12.2 Greedy Beam-16 (M=1)` | `0.651` | `80.72%` | `3/40` | `2` | `1` | `32.3%` (`11/34`) | `12,406` |
| `v12.2 Sample Min-P Beam-16 (M=1)` | `0.941` | `67.55%` | `8/40` | `6` | `2` | `32.3%` (`11/34`) | `13,136` |
| `v12.2 Rollout_FluOnly (Beam-16, M=16)` | `1.521` | `2.70%` | `18/40` | `16` | `4` | `41.1%` (`14/34`) | `193` |
| **`v12.2 Rollout_Unified_BB (Beam-16, M=16)`** | **`1.606`** (`-0.309`) | **`1.92%`** | **`5/40`** (`-28.6%`) | **`4`** | **`1`** | **`58.8%`** (`20/34`) | **`192`** |

### Benchmark B — Gate-3 Open-Slot Defeasible Reasoning & Planning in Live Chat (`100%` Unseen Entities)

- **Exhaustive `G3VetoTM` Verification:** **`1,024 / 1,024` exact** across all `4` actions × `256` precondition bitmasks (`TP = 912, FP = 0, FN = 0, TN = 112`).
- **Live Chat Reasoning Suite:** **`8 / 8` PASS (`avg 236 us/query`)**:
  - `LOGIC_0..1`: 3-hop & inverse spatial transitivity (`citadel -> observatory -> cloister -> sanctum`, `73–175 us`).
  - `LOGIC_2..4`: Multi-agent give + move + `"dropped it"` anaphora retraction (`Marcus`, `Elena`, `silver_key`, `186–299 us`).
  - `LOGIC_5`: Defeasible corridor collapse reachability (`Tariq`, `atrium -> gallery -X- crypt`, `235 us`).
  - `LOGIC_6..7`: Locked-door key-acquisition multi-step Veto-BFS plans (`Nadia -> amber_key -> terrace -> unlock sanctum -> sanctum -> relic`, `322 us`; `Victor -> cloister -> jade_key -> unlock belfry -> belfry -> sapphire`, `364 us`).

### Benchmark C — Before/After Live Chat Diagnosis (`v11` -> `v12.2` -> `v13`)

**What `v12.2` + Exact Q32 Top-16 Tree Beam fixed:**
1. **Zero rare-subword gibberish:** Pure-integer Q32 Top-16 Tree Beam (`chat_topk_beam`, `0 FP`) eliminated depth-by-depth rare-subword subtree traps (`"to-famping"`, `"gotana"`) and sharpened story rollout NLL by `-0.309 b/tok` (`1.915 -> 1.606`).
2. **Eliminated Turn-0 `<|thought|>` bleed on `.` prompts:** Isolating `<|thought|> -> <|assistant|>` cut `reason` BPB by `-0.0691` and `TURN0` by `-0.1556 bpt` at Gate 1 (`5.4807 bpt` at 50M).

## Alien-Chat `v13` — Clean Natural-English Corpus + `bb_anchor` Grounding (`41.96 MiB`, `0 FP`)

In `v12.2`, `12%` (`6M` tokens) of `train_chat50m.u16` was repetitive synthetic puzzle prose (`"greenhouse"`, `"blue key"`, `"Clara dropped the badge"`) and `everyday-conversations` was upsampled `4×` with `9,040` identical copies of `"Hello! How can I help you today?"`. **`v13`** (`prep_v13_clean_corpus.py`, `data/data_meta_v13.json`) keeps 100% drop-in binary and `V = 8192` metadata compatibility with `v12.2` while upgrading both data and decoding:

- **0% Synthetic Puzzle Prose & 0% Math/Editing Boilerplate:** Completely strips synthetic logic templates from the generative LM stream (leaving 100% of logic/planning to the `35.6 KiB` Gate-3 Blackboard co-processor in `nl_blackboard.h`), filters `smol-magpie-ultra` to pure conversational English categories only (excluding `coding`, `math`, `editing`, `data-analysis`), strips boilerplate `"Hello! How can I help you today?"` Turn-0 greetings from `80%` of `everyday-conversations` (cutting that opening from `~16%` to `0.97%`), and allocates `20.74M` clean chat + `0.26M` 16 canonical identity pairs + `14.0M` Cosmopedia (`1.5M` Q&A + `12.5M` prose) + `15.0M` TinyStories (`1.5M` story-chat + `13.5M` prose). Verified `0` `<|thought|>` tokens and `0` puzzle/boilerplate marker hits.
- **`bb_anchor` Grounding & Chat-Reply Fixes (`alien_chat.c`):** Anchors Entity Blackboard drift checks in `generate_reply_tokens` to the pre-generation `bb_anchor` whenever named entities already exist (preventing a single fallback token from hijacking character continuity), scopes `"Once upon"` restart vetoes to `turn_toks >= 8` in chat replies, and tightens chat-mode Typical-Set excess NLL to `1.2 b/tok` with a capped `pkw_hits` bonus.

### `v11` -> `v12.2` -> `v13` Held-Out Natural-English BPB (Solo Core 0, `results_v13_50m_final_domains.json`)

Final `v13` checkpoint: `ckpt_alien_chat_v13_B128_42M.bin` (`43,998,076 B` = `41.96 MiB`, hash `0xf8e5b385ed00d867`, `FP_AUDIT: SRC_FP_HITS=0 ASM_FP_HD=0 ASM_FP_AC=0`).

| Held-Out Split (Byte-Identical) | `v11` BPB | `v12.2` BPB | **`v13` BPB** | `Δ (v13 - v12.2)` | `v13` L1 | `v13` Bigram Floor | `v13` `1c us/tok` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`story` (50K)** | `1.4362` | `1.4311` | **`1.4190`** | **`-0.0121`** | `1.4379` | `1.4622` (`-0.0432`) | `62.32` |
| **`edu` (50K)** | `1.9452` | `1.9546` | `1.9573` | `+0.0027` | `1.9265` | `1.7263` | `70.67` |
| **`chat` (50K)**\* | `1.8225` | `1.8295` | `1.8675` | `+0.0380` | `1.8573` | `1.8423` | `69.36` (`TURN0 5.9588`) |
| **`clean_mix` (150K)** | `1.7450` | `1.7490` | `1.7583` | `+0.0092` | `1.7497` | `1.6802` | `66.50` |

*\*Removing `9,040` copies of `"Hello! How can I help you today?"` and `magpie` coding/math rows shifted `val_chat`'s own Bigram floor from `1.8257` -> `1.8423` (`+0.0166`).*

### `v13` Benchmark A, B & C (`results_alien_chat_v13_bench.txt`, Solo Core 0, `M = 16`)

| Benchmark A Arm (40 Held-Out Stories, 48 Toks) | NLL (`b/tok`) | `Rep-3` | **`AnyDrift`** | **`Ungrounded`** | **`PClash`** | `KeepNam` | Solo-Core `tok/s` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v12.2 Rollout_Unified_BB (M=16)` | `1.606` | `1.92%` | `5/40` | `4` | `1` | `58.8%` (`20/34`) | `192` |
| `v13 Greedy Beam-16 (M=1)` | `0.736` | `77.13%` | **`1/40`** | **`1`** | **`0`** | `32.3%` (`11/34`) | `11,365` |
| `v13 Sample Min-P Beam-16 (M=1)` | `0.923` | `72.18%` | `5/40` | `4` | `1` | `44.1%` (`15/34`) | `10,287` |
| `v13 Rollout_FluOnly (M=16)` | `1.904` | `3.02%` | `30/40` | `27` | `17` | `26.4%` (`9/34`) | `183` |
| **`v13 Rollout_Unified_BB + bb_anchor (M=16)`** | `2.154` | `5.52%` | **`2/40`** (`95%` clean!) | **`1`** (`-75%` vs `v12.2`) | **`1`** | **`55.8%`** (`19/34`) | **`187`** |

- **Benchmark B (Gate-3 Co-Processor):** `G3VetoTM_Exhaustive`: **`1,024 / 1,024` exact**; **`8 / 8` PASS (`avg 236 us/query`)**.
- **Benchmark C (Honest Live Transcript Diagnosis):**
  - **100% eliminated synthetic puzzle bleed & math/editing spam:** Zero occurrences of `"greenhouse"`, `"blue key"`, `"brass key"`, `"badge"`, `"Leo"`, `"Sarah"`, `"revised version"`, `"solve this problem"`, or `"3x^2"` across all prompts (compared to `v12.2` replying `"Yes, the library is locked and requires the brass key"` and `"pick up the blue key"`).
  - **Honest 42 MiB 4-gram+Blackboard frontier:** On open-ended multi-sentence world-knowledge prompts (`"Explain why the sky looks blue..."`), a `41.96 MiB` `B = 128` pure-Tsetlin LM trained on `50M` tokens still has shallow long-range topic control and can drift between conversational/identity/story modes mid-paragraph. Scaling to `200M–1B` clean tokens at `B = 256..512` on multi-core CPUs (`~200 ktok/s` on 16 cores) is the next frontier.

## Quick Desktop Setup & Chat (Linux, macOS, Windows MSYS2)

```bash
git clone https://github.com/Setarip2014/Tsetlin-LM.git
cd Tsetlin-LM/alien-chat

# 1. Download & decompress the pre-trained 41.96 MiB v13.0 checkpoint (~29 MiB gzipped)
curl -L https://github.com/Setarip2014/Tsetlin-LM/raw/checkpoints/ckpt_alien_chat_v13_B128_42M.bin.gz \
  | gunzip > ckpt_alien_chat_v13_B128_42M.bin
# (v12.2 is also archived at .../raw/checkpoints/ckpt_alien_chat_v12_B128_42M.bin.gz)

# 2. Compile the 0-FP pure-C99 REPL (Linux / macOS / Windows MSYS2 MinGW64)
#    On Windows MSYS2 MinGW64, ensure /c/msys64/mingw64/bin is on PATH and output alien_chat.exe
gcc -O3 -std=c99 -Wall -Wextra -Werror -march=native -pthread -o alien_chat alien_chat.c

# 3. Launch interactive pure-C REPL (defaults to ckpt_alien_chat_v13_B128_42M.bin)
./alien_chat --M 16
./alien_chat --bench-suite --M 16
```

## Full From-Scratch Training Reproduction

```bash
cd alien-chat

# 1. Build base V=8192 artifacts & held-out val splits (~3.5 min; requires pyarrow, sentencepiece)
python3 prep_chat_corpus.py

# 2. Build the clean natural-English 50M-token v13 training stream (~2.8 min)
python3 prep_v13_clean_corpus.py

# 3. Compile both 0-FP C99 binaries
gcc -O3 -std=c99 -Wall -Wextra -Werror -march=native -pthread -o hd_tm_chat hd_tm_chat.c
gcc -O3 -std=c99 -Wall -Wextra -Werror -march=native -pthread -o alien_chat alien_chat.c

# 4. Train resumable 50M-token v13 checkpoint (adjust --threads to your CPU core count, e.g. 16)
./hd_tm_chat --train data/train_chat50m_v13.u16 --val data/val_clean_mix.u16 \
  --tree data/semfreq_tree_chat8192.bin --rank data/tok_rank_chat8192.u16 \
  --morph data/morph_chat8192.bin --val-bytes 605027 \
  --buckets 128 --shared-trunk 1 --l2 1 --popcnt 1 --bb-native 1 \
  --topic-route 1 --topic-bank2 1 --prompt-bank 1 --topic-clauses 0 --pkw-shift 7 \
  --threads 4 --train-tokens 50000000 --epochs 2 --save-ckpt ckpt_alien_chat_v13_B128_42M.bin
```
