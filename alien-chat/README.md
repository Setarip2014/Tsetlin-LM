# Alien-Chat (`V = 8192`, `41.96 MiB`, `0 FP`, `0 Backprop`)

A pure-integer, pure-Tsetlin **`V = 8192`** multi-domain English + conversational + story + reasoning language model and interactive C99 REPL (`alien_chat`), trained on a **50M-token multi-domain corpus** (`100M` token-steps / 2 epochs) with **zero floating-point operations** (`0` FP source keywords, `0` FP CPU instructions in `objdump -d`) and **zero backpropagation / Adam / BPTT**.

## Architecture (`43,997,452 B` = `41.96 MiB`)

| Component | File | Footprint | Role |
| :--- | :--- | :---: | :--- |
| **Layer 1 Dual-Key MoE (`B = 128`)** | `hd_tm_chat.c` | `41,680,896 B` (`39.75 MiB`) | Frequency-striped `(tok_lag0, tok_lag1)` routing (`2 × 128` buckets × `1,024` clauses, `L = 16`, `4-gram + slow bundle`, `d0..4` `int8`, `d5..8` `int4`) |
| **Always-On Shared Base Trunk** | `hd_tm_chat.c` | `162,816 B` (`159.0 KiB`) | `1,024` always-on clauses preventing `B = 128` bucket starvation on rare contexts |
| **3-Tier Factored Leaf Pool (`d9..12`)** | `hd_tm_chat.c` | `1,990,144 B` (`1.90 MiB`) | `512` `SemFreq` leaf subtrees (`d9..12`, `V = 8192`) with sparse `int4` leaf clauses |
| **Layer 2 Crisp Critic + `W=512` POPCNT + EntityBB** | `hd_tm_chat.c`, `../hd-tm/stream_bb_dyn.h` | `162,816 B` + `728 B` + `52 B` | `1,024` crisp `tol = 0` clauses over L1 thermometer + `W = 32` Bloom + `W = 512` POPCNT retrieval + open-slot `DynEntityBB` + chat-role state + 4-head subtree-gated bitwise induction (`H1..H4`, `52 B`) |
| **Pure-C BPE-8192 Codec** | `bpe_codec.h` | `158,015 B` (data) | Zero-Python, zero-FP SentencePiece BPE-8192 encoder/decoder (`4/4` exact encode + decode parity vs `sentencepiece`) |
| **Rollout-Veto Search Critics** | `alien_chat.c` | `3,840 B` | `FluencyVetoTM` (`1.5 KiB`) + `BBVetoTM` (`0.75 KiB`) over `M = 16`, `H = 8` receding-horizon trajectories |
| **Gate-3 Defeasible Blackboard + Veto-BFS Co-Processor** | `nl_blackboard.h` | `35,592 B` | Open-slot (`16` anonymous slots) syntax binder + 4 Horn `RuleTM`s (`K = 8` ticks) + per-action `G3VetoTM` (`1,024/1,024` exact truth table) + microsecond Veto-BFS planner |

## Hard-Constraint Verification (Gate 0 — `results_chat_gate0.json`)

- **Zero Floating Point (`FP = 0`):** `0` regex hits for `\b(float|double|exp|log|tanh|sqrt)\b` across `hd_tm_chat.c`, `alien_chat.c`, `bpe_codec.h`, `nl_blackboard.h`, `../hd-tm/hd_luts.h`, and `../hd-tm/stream_bb_dyn.h`; **`0` FP CPU instructions** in `objdump -d hd_tm_chat` and `objdump -d alien_chat` (both compile with `-Wall -Wextra -Werror`).
- **True Cross-Entropy Scoring:** `pq = (y == 1) ? q : (4096 - q)` at every depth `d0..12`. Untrained `B = 128` Val-Mix BPB = **`3.3847`** (exact 13-bit uniform CE, strictly above Unigram `2.6370`).
- **Bit-Exact `T = 4` Bucket-Sharded Determinism + Checkpoint Save/Reload:** Verified identical `LOSS_Q32 = 7286577278979173` and `WEIGHT_HASH = 0xb4c0658b99a4838c` across repeated 4-thread runs and reload.
- **Pure-C BPE-8192 Parity:** `4/4` exact encode and `4/4` exact decode match against Python `sentencepiece`.

## 50M-Token Multi-Domain Corpus (`prep_chat_corpus.py`, `data/data_meta.json`)

| Domain | Sources | Train Tokens | Held-Out Val Tokens | Val Uniform | Val Unigram | Val Bigram (Dirichlet) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Chat (36%)** | `smoltalk/everyday-conversations`, `databricks-dolly-15k`, `oasst1` (EN), `smol-magpie-ultra` | `18.0M` | `50,000` (`190.5 KB`) | `3.4123` | `2.6798` | `1.8257` |
| **Educational (28%)** | `cosmopedia-100k` | `14.0M` | `50,000` (`222.5 KB`) | `2.9217` | `2.4834` | `1.7529` |
| **Stories (24%)** | `TinyStoriesV2-GPT4` | `12.0M` | `50,000` (`192.1 KB`) | `3.3841` | `2.4467` | `1.4911` |
| **Reasoning (12%)** | Deterministic multi-hop spatial, defeasible give/drop, corridor collapse, locked-door planning, identity (100% OOD entity split on Val) | `6.0M` | `50,000` (`163.1 KB`) | `3.9844` | `3.0202` | `2.1142` |
| **Mixed Total** | Shuffled document-level stream (`<\|user\|>`, `<\|thought\|>`, `<\|assistant\|>`, `<\|end\|>`) | **`50,000,000`** | **`200,000`** (`768.2 KB`) | `3.3847` | `2.6370` | `1.7870` |

## Gate 1 Ablation (`500K × 2 ep`, `results_chat_g1.json`)

| Arm | MiB | Val-Mix BPB | L1 BPB | L2+BB Δ | `Pol1` | `Pol2` | `1c us/tok` | `4c tok/s` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `g1_B64_L1only` | `21.77` | `2.0119` | `2.0504` | `-0.0386` | `11.84` | `—` | `30.27` | `55,841` |
| `g1_B64_trunk` | `21.93` | `2.0019` | `2.0434` | `-0.0415` | `10.15` | `—` | `39.09` | `42,194` |
| `g1_B64_trunk_L2pop` | `22.08` | `1.9824` | `2.0361` | `-0.0537` | `10.18` | `116.11` | `63.61` | `31,368` |
| `g1_B128_trunk_L2pop` | `41.96` | `1.9826` | `2.0396` | `-0.0570` | `5.86` | `116.38` | `58.88` | `30,073` |

## 50M-Token (`100M` Token-Step) Learning Curve (`B = 128`, `41.96 MiB`, `T = 4` Cores)

Resumable `12.5M`-token chunks (`results_chat50m_B128_*.json`), final checkpoint hash `0x25703a608a553eea`:

| Cumulative Steps | Anneal Epoch (`w_shift`) | Val-Mix BPB | L1 BPB | L2+BB Δ | `Pol1` | `Pol2` | Chunk Time | `4c tok/s` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `12.5M` | `ep1` (`0`) | `1.8126` | `1.8385` | `-0.0259` | `49.25` | `118.91` | `435.8s` | `28,685` |
| `25.0M` | `ep1` (`0`) | `1.7802` | `1.8076` | `-0.0275` | `72.00` | `119.56` | `411.7s` | `30,364` |
| `37.5M` | `ep1` (`0`) | `1.7711` | `1.8014` | `-0.0303` | `86.44` | `119.76` | `408.5s` | `30,598` |
| `50.0M` | `ep1` (`0`) | `1.7770` | `1.8004` | `-0.0234` | `94.50` | `119.69` | `421.3s` | `29,668` |
| `62.5M` | `ep2` (`1`) | `1.7715` | `1.7924` | `-0.0209` | `97.08` | `122.13` | `303.6s` | `41,175` |
| `75.0M` | `ep2` (`1`) | `1.7750` | `1.8031` | `-0.0282` | `99.19` | `122.36` | `309.4s` | `40,403` |
| `87.5M` | `ep3` (`2`) | `1.7739` | `1.7991` | `-0.0252` | `99.70` | `123.79` | `258.2s` | `48,413` |
| **`100.0M`** | **`ep4` (`3`)** | **`1.7596`** | `1.7889` | **`-0.0293`** | **`99.82`** | **`124.25`** | **`233.5s`** | **`53,538`** |

## Final Per-Domain Held-Out Val BPB (`results_chat50m_final_domains.json`, Solo Core 0)

| Held-Out Split | Val BPB | L1 BPB | L2+BB Δ | `d0..6` | `d7..8` | `d9..12` | Unigram | Bigram | Δ vs Bigram | `1c us/tok` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`mix` (200K)** | **`1.7596`** | `1.7889` | `-0.0293` | `1.0329` | `0.2389` | `0.4878` | `2.6370` | `1.7870` | **`-0.0274`** | `58.30` |
| **`chat` (50K)** | **`1.8225`** | `1.8227` | `-0.0003` | `1.0594` | `0.2413` | `0.5218` | `2.6798` | `1.8257` | **`-0.0032`** | `57.67` |
| **`story` (50K)** | **`1.4362`** | `1.4643` | `-0.0282` | `0.8151` | `0.2162` | `0.4049` | `2.4467` | `1.4911` | **`-0.0549`** | `57.24` |
| **`reason` (50K OOD)** | **`1.8135`** | `1.9373` | **`-0.1238`** | `1.1723` | `0.2343` | `0.4069` | `3.0202` | `2.1142` | **`-0.3007`** | `71.68` |
| **`edu` (50K)** | `1.9452` | `1.9311` | `+0.0140` | `1.0957` | `0.2599` | `0.5896` | `2.4834` | `1.7529` | `+0.1923` | `60.62` |

## Interactive Generation, Grounding & Reasoning Benchmarks (`results_alien_chat_bench.txt`, Solo Core 0)

### Benchmark A — 40 Held-Out `V = 8192` Stories (`48` Generated Tokens, `M = 16`, Solo Core)

| Decode Mode | NLL (`b/tok`) | `Rep-3` | `AnyDrift` | `Ungrounded` | `Pronoun Clash` | `KeepNam` | Solo-Core `tok/s` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Greedy (M=1)` | `0.944` | `69.06%` | `5/40` | `3` | `2` | `35.2%` (`12/34`) | `16,273` |
| `Sample T=0.8 (M=1)` | `2.160` | `44.21%` | `11/40` | `8` | `8` | `55.8%` (`19/34`) | `15,650` |
| `Rollout_FluOnly (M=16)` | `1.770` | **`0.62%`** | `22/40` | `19` | `9` | `47.0%` (`16/34`) | `278` |
| **`Rollout_Unified_BB (M=16)`** | `1.915` | **`1.35%`** | **`7/40`** (`-37.5 pp`) | `6` | **`2`** | **`58.8%` (`20/34`)** | **`279`** |

### Benchmark B — Gate-3 Open-Slot Defeasible Reasoning & Planning in Live Chat (`100%` Unseen Entities)

- **Exhaustive `G3VetoTM` Verification:** **`1,024 / 1,024` exact** across all `4` actions × `256` precondition bitmasks (`TP = 912, FP = 0, FN = 0, TN = 112`).
- **Live Chat Reasoning Suite:** **`8 / 8` PASS (`avg 232 us/query`)**:
  - `LOGIC_0..1`: 3-hop & inverse spatial transitivity (`citadel -> observatory -> cloister -> sanctum`, `63–173 us`).
  - `LOGIC_2..4`: Multi-agent give + move + `"dropped it"` anaphora retraction (`Marcus`, `Elena`, `silver_key`, `162–267 us`).
  - `LOGIC_5`: Defeasible corridor collapse reachability (`Tariq`, `atrium -> gallery -X- crypt`, `443 us`).
  - `LOGIC_6..7`: Locked-door key-acquisition multi-step Veto-BFS plans (`Nadia -> amber_key -> terrace -> unlock sanctum -> sanctum -> relic`, `279 us`; `Victor -> cloister -> jade_key -> unlock belfry -> belfry -> sapphire`, `269 us`).

### Benchmark C — Honest Diagnosis: The `<|assistant|>` Turn-Boundary Routing Blindspot

While the model beats Smoothed Bigram across `mix`, `chat`, `story`, and `reason`, keeps `V = 8192` story rollouts grounded (`KeepNam = 58.8%`, `Rep-3 = 1.35%` at `279 tok/s`), and answers arbitrary unseen-entity multi-hop/planning prompts in `~0.23 ms`, **single-turn open-ended chat prompts** (e.g., `"Explain why the sky looks blue during the day."` or `"Tell me a short story about Clara"`) frequently derail at reply token `0`.

**Root Cause (Exact Architectural Seam):**
At the turn boundary `<|user|> ... ?\n<|assistant|>`, the immediate lags are `tok_lag0 = <|assistant|>`, `tok_lag1 = \n`, `tok_lag2 = ?`. Because Layer 1's Dual-Key MoE routes strictly on `(tok_lag0, tok_lag1)` and Banks 0–1 read `(lag0, lag1, lag2)`, **100% of all 120,000+ user prompts collide into the exact same bucket pair `(<|assistant|>, \n)` at reply token `0`**—blinding `98%` of the model's `41.96 MiB` capacity to the user's question keywords (`sky`, `blue`, `Clara`)!

**Next-Generation Fix (`v12`):**
1. **Content-Aware Turn-Boundary Routing:** Whenever `tok_lag0` is a control/turn-boundary token (`<|assistant|>`, `<|thought|>`, `\n`), route `Table B` (and feed Bank 1/2) using the **last non-stopword content token** (or a deterministic prompt-keyword signature) from the preceding `<|user|>` span instead of `\n`.
2. **Prompt-Keyword Copy & Attention Bank:** Index the user turn's high-IDF content tokens into a lightweight pure-integer copy/relevance bank so the opening sentence of `<|assistant|>` stays anchored to the user's topic before autoregressive 4-gram + POPCNT continuation takes over.
3. **Training Scale:** On a 16-core CPU (`~180–215 ktok/s` linear scaling from our `53.5 ktok/s` 4-core rate), `200M–1B` tokens across `B = 256..512` buckets trains in ~20–90 minutes.

## Build, Train & Chat Reproduction

```bash
cd alien-chat

# 1. Build the 50M-token multi-domain V=8192 corpus (~3.5 min; requires pyarrow, sentencepiece, huggingface_hub)
python3 prep_chat_corpus.py

# 2. Compile both 0-FP C99 binaries
gcc -O3 -std=c99 -Wall -Wextra -Werror -march=native -pthread -o hd_tm_chat hd_tm_chat.c
gcc -O3 -std=c99 -Wall -Wextra -Werror -march=native -pthread -o alien_chat alien_chat.c

# 3. Verify Gate 0 (FP=0 src+asm, BPE-8192 parity, untrained CE, T=4 bit-exact determinism)
python3 run_chat_train.py gate0

# 4. Train resumable 50M-token checkpoint (adjust --threads to your CPU core count, e.g. 16)
./hd_tm_chat --train-file data/train_chat50m.u16 --val-file data/val_mix.u16 \
  --tree-file data/semfreq_tree_chat8192.bin --rank-file data/tok_rank_chat8192.u16 \
  --morph-file data/morph_chat8192.bin --val-bytes 768158 \
  --buckets 128 --shared-trunk 1 --l2 1 --popcnt 1 --bb-native 1 \
  --threads 4 --train-tokens 50000000 --epochs 2 --save-ckpt ckpt_alien_chat_B128_42M.bin

# 5. Launch interactive pure-C REPL or run full benchmark suite
./alien_chat --ckpt ckpt_alien_chat_B128_42M.bin --M 16
./alien_chat --ckpt ckpt_alien_chat_B128_42M.bin --bench-suite --M 16
```
