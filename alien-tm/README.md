# Alien-TM: Pure-Integer Reasoning Tsetlin Machines (`0 FP`, `0 Backprop`, `0 BPTT`, `0 Adam`)

> *"Stop trying to make a Tsetlin Machine imitate a 40-layer differentiable Transformer. Let it reason the way a massively parallel, learned discrete Boolean engine wants to reason."*

This research suite explores **three native "alien" reasoning primitives** for pure-integer Tsetlin Machines (`int8_t` TA automata, `uint64_t` bitboards, stochastic Type I / Type II updates, **0 floating-point CPU instructions**, **0 backprop/BPTT/Adam**):

1. **The Boolean Blackboard (Time Instead of Depth):** Running a tiny 1-layer relational clause bank recurrently over crisp bitboard state for `K` internal thought ticks until fixed point — trading vertical depth for microsecond recurrence.
2. **Reasoning by Veto (Hard Binary Constraint Satisfaction):** Pairing a fast intuitive generator with dedicated learned Tsetlin Veto Critics that reject impossible worlds with hard binary vetoes instead of smeared softmax probabilities.
3. **Speed as Intelligence (Microsecond Horizontal Rollout Tree Search):** Exploiting `~30,000+ tok/s` single-core CPU inference to clone compact state, simulate dozens of multi-step futures in milliseconds, prune violations with learned Boolean critics, and commit to verified trajectories.

---

## Hard Constraints Verified Across All 7 Binaries (Pillars 1–3 + Viability Gates 1–3 + `v9` Blackboard-Native)

| Binary | C99 Source | Source FP Regex Hits | `objdump -d` FP CPU Instructions | Bit-Exact Determinism |
| :--- | :--- | :---: | :---: | :---: |
| `bb_logic` | `bb_logic.c` | `0` | `0` | PASS (`0x2b36e8ab0e624351`) |
| `alien_world_lm` | `alien_world_lm.c` | `0` | `0` | PASS (`0x99b54ab1343b9638`, 3 seeds) |
| `alien_ts_search` | `alien_ts_search.c` (+ `../hd-tm/hd_tm_v8.c`, `hd_luts.h`) | `0` | `0` | PASS (`Val-100K LOSS_Q32 = 1454273956998537`, `1.224507 BPB`) |
| `bench_scale` | `bench_scale.c` | `0` | `0` | PASS (`0x0000000000a22e31`, identical across layouts/THP) |
| `alien_unified` | `alien_unified.c` (+ `bpe512_morph.h`, `../hd-tm/hd_tm_v8.c`) | `0` | `0` | PASS (`V8 = 0xbdd53236f9ff207d`, `critic = 0x3b3b9676b48ab8c7`, 5 arms) |
| `alien_unified_v9` | `alien_unified_v9.c` (+ `bpe512_morph.h`, `../hd-tm/stream_bb512.h`, `hd_tm_v9.c`) | `0` | `0` | PASS (`V9 = 0x8f20a32fc178e13a`, `LOSS_Q32 = 1430876501731634`, `1.204807 BPB`) |
| `alien_nl_reason` | `alien_nl_reason.c` | `0` | `0` | PASS (`0x522d901d74ba1f66`, 5 seeds) |

---

## Pillar 1: Relational Boolean Blackboard Lab (`bb_logic.c`, `results_p1_summary.json`)

Tests whether a single tiny relational Tsetlin layer running for `K` internal ticks can learn multi-hop logic, zero-shot OOD depth generalization, curriculum-free outcome-only learning, **unsupervised latent-predicate invention**, and **live non-monotone retraction** — plus a **22× larger propositional control**.

### Summary Results

| Task | Model Bytes | Setting / Control | `K=1` Tick BalAcc | `K=10..16` Fixed-Point BalAcc | Key Finding |
| :--- | :---: | :--- | :---: | :---: | :--- |
| **1.1 Multi-Logic (`Reachable`)** | `10.25 KiB` | Train `N=8` (depth `<= 3`) -> OOD `N=28` (depths `1..12`) | `58.45%` | **`100.00%`** (`0 / 79,224` FP) | Exact `DoorOpen ∧ Alive` transitive closure, zero-shot to `3.5×` entities & `4×` depth |
| **1.1 Multi-Logic (`HasAccess`)** | `10.25 KiB` | Train `N=8` -> OOD `N=28` (`Reachable ∧ Carries`) | `50.00%` | **`99.98%`** (`0 / 93,663` FP) | Compositional multi-predicate rule with zero false positives |
| **1.1 Multi-Logic (`NorthOf` / `NE`)** | `10.25 KiB` | Train `N=8` -> OOD `N=28` / `N=12` | `61.73%` / `50.00%` | `78.90%` / `81.27%` (`0` FP) | Exact soundness (`0` FP); 1 stray veto clause reduced `NorthOf` recall at ep6 vs `92.55%` at ep3 |
| **1.2 Outcome-Only `e2e_reach`** | **`1.12 KiB`** | **ZERO intermediate tick labels**, Train `K=6` -> OOD `N=20` | `66.70%` | **`100.00%`** (`F1 = 100.00%`, `0` FP) | Pure local final-tick Type I/II bootstraps outward to exact transitive closure (`6.3 us/query`, vs `TrainK=1`: `78.36%`) |
| **1.3 Latent `(Red-Blue-Green)+`** | `2.88 KiB` | **Shortcut-proof**, ZERO hidden labels, OOD `N=16` (`K=10`) | `H=0` control: `56.29%` | **Wake-Sleep Abduction: `99.23%` peak** (`88.70%` mean, **5/5 seeds**) | **5/5 seeds** invented latent `Hidden = Red∧Blue` or `Blue∧Green` + recursion! Temporal DFA failed (`50.97%`); Counterfactual bit-flip partial (`60.73%`) |
| **1.4 Defeasible + Live Retraction** | `4.38 KiB` | Nested exceptions (`Passable`, `CanReachDef`) + mid-inference retraction | `50.00%` | **`100.00%`** OOD16; Retraction F1: `66.99%` (OR) -> **`96.98%`** (Recompute) | Eliminated `93.7%` of stale phantom facts (`4,371 -> 276` FP), `256/256` zero-oscillation halts; exposes classic Datalog cyclic self-support |
| **1.5 Propositional Control** | `224.0 KiB` (`22×`) | Flat non-relational TM on `N=8` `NorthOf` | — | ID8: `77.26%`, OODDepth8: `63.41%` | Cannot execute on `N > 8` at all |

**Key Algorithmic Discoveries from Pillar 1:**
- **Logical Occam Drift Law (`p_mem = 1/4, p_fgt = 1` + Type-II-only negative recruitment):** Standard Granmo `boost_tp = 1` has strictly positive drift on 50% pure-noise bits and bloats sparse relational clauses with ~30 `NOT` literals. Requiring `> 80%` witness invariance immediately prunes all noise and decompiles TA states directly into exact 2-to-3-literal Prolog Horn clauses.
- **Wake-Sleep Hypothesis Re-Proposal + 1-Bit Boolean Abduction:** Random-projection Temporal DFA fails (`50.97%`) on relational hidden-predicate discovery because hidden facts live on `(x, z)` rather than `(x, y)`. Pairing 1-bit counterfactual abduction with Wake-Sleep re-proposal escapes discrete zero-gradient plateaus on **5/5 seeds** (up to `99.23%` OOD BalAcc / `99.02%` F1).

---

## Pillar 2: End-to-End Text-In / Text-Out Alien World-State LM (`alien_world_lm.c`, `results_p2_summary.json`)

Connects all four modules end-to-end (**`90,816 B` = `88.69 KiB`** total learned `int8` TA parameters, trained in **`~0.5 s`** on 1 CPU core, vs a **`245,760 B` (`240 KiB`)** Surface Token-Stream TM control):
1. **Learned Text-to-Blackboard Tsetlin Binder** (`0` regex, `99.5%–100.0%` binding accuracy across paraphrases & distractors).
2. **Learned `K`-Tick Relational Blackboard** (`Passable`, `Reachable`, `NorthOf`, `ObjLoc`).
3. **Learned Per-Action-Type Hard-Veto Critic** (`2.50 KiB`, `MOVE`/`PICKUP`/`DROP`/`UNLOCK`).
4. **Microsecond Forward Rollout Tree Search** over cloned bitboards with `O(1)` FNV-1a state deduplication.

### Benchmark 2A: Multi-Hop Natural-Language QA (Trained `<= 3` Hops -> Tested OOD `6` Hops; 3 Seeds)

| Model (`Bytes`) | Split | Binder Acc | `Q1` Where (`8-way`) | `Q2` North `2+` | `Q3` Reach `2+` | `Q4` 0-Shot `CanGet` | Latency / Story |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Surface Token TM (`240 KiB`) | ID 3-hop / OOD 6-hop | — | `31.8%` / `23.0%` | `93.0%` / `71.2%` | `77.1%` / `68.4%` | `0-shot N/A` | `9–11 us` |
| Alien-TM `K=1` (`88.7 KiB`) | ID 3-hop / OOD 6-hop | `99.5%` / `99.5%` | `100.0%` / `100.0%` | `50.0%` / `50.0%` | `50.0%` / `50.0%` | `50.5%` / `33.2%` | `31–36 us` |
| **Alien-TM `K=8` (`88.7 KiB`, seed 42)** | ID 3-hop / OOD 6-hop | `99.5%` / `99.5%` | **`100.0%` / `100.0%`** | **`100.0%` / `100.0%`** | **`99.6%` / `95.1%`** | **`93.1%` / `92.3%`** | `94–141 us` |
| **Alien-TM `K=8` (`88.7 KiB`, seed 43)** | ID 3-hop / OOD 6-hop | **`100.0%` / `100.0%`** | **`100.0%` / `100.0%`** | **`100.0%` / `100.0%`** | **`100.0%` / `100.0%`** | **`100.0%` / `100.0%`** | `~140 us` |

### Benchmark 2B: Reasoning by Veto (`2.50 KiB` Learned Veto Critic, 3 Seeds)
- **Veto Critic BalAcc:** `99.83%` (seed 42), **`100.00%`** (seed 43), `99.81%` (seed 44) — `100.00%` TPR across all 3 seeds!
- **Continuation Violation Rate:** Generator-only = **`89.96%–92.13%`** illegal actions -> Generator + Learned Hard-Veto Critic = **`0.00%` (`0 / 521` violations across all 3 seeds!)**.
- **Decompiled Learned Veto Laws (read straight from `int8` TA states):**
  ```prolog
  [4x ALLOW MOVE  ] :- ACT_MOVE AND NOT Dead(ag) AND HasRoom(ag) AND IsRoom(tg) AND Door(rm,tg) AND Passable(rm,tg) AND Reachable(rm,tg)
  [3x VETO  MOVE  ] :- ACT_MOVE AND HasRoom(ag) AND IsRoom(tg) AND NOT Passable(rm,tg)
  [3x ALLOW PICKUP] :- ACT_PICKUP AND NOT Dead(ag) AND HasRoom(ag) AND IsItem(tg) AND LooseAtRoom(tg,rm) AND ObjLoc(tg,rm)
  [4x ALLOW DROP  ] :- ACT_DROP AND NOT Dead(ag) AND HasRoom(ag) AND IsItem(tg) AND Carries(ag,tg) AND ObjLoc(tg,rm) AND CarriedByAny(tg)
  [3x ALLOW UNLOCK] :- ACT_UNLOCK AND NOT Dead(ag) AND HasRoom(ag) AND IsRoom(tg) AND Door(rm,tg) AND Locked(rm,tg) AND HasLockKey(tg) AND CarriesReqKey(ag,tg) AND RoomLockedAny(tg)
  [2x VETO  UNLOCK] :- IsRoom(tg) AND NOT CarriesReqKey(ag,tg)
  ```

### Benchmark 2C: Speed as Intelligence — 1-Key, 2-Key & OOD 3-Key English Vault Planning (`200` Puzzles × 3 Seeds)

| Planner Arm | 1-Key Solved (Opt `6.0`) | 2-Key Solved (Opt `9.0`) | **OOD 3-Key Solved (Opt `12.0`)** | Illegal Plans | 1-Core Latency (OOD 3-Key) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Greedy_NoVeto (M=1)` | `0.0%` | `0.0%` | `0.0%` | `100.0%` | `31 us` |
| `Greedy_Veto (M=1)` | `26.5%` | `17.5%` | `17.0%` (`13.5–17.0%`) | `0.0%` | `203 us` |
| `Rollout_NoVeto (M=256)` | `0.0%` | `0.0%` | `0.0%` | `100.0%` | `131 us` |
| `Rollout_Veto (M=16)` | **`100.0%`** | **`100.0%`** | `81.0%` | `0.0%` | `135 us` |
| **`Rollout_Veto (M=64)`** | **`100.0%`** | **`100.0%`** | **`100.0%` (`600/600`)** | **`0.0%`** | **`135 us` (`0.135 ms`)** |
| **`Blind_Veto_BFS (M=256, ZERO heuristic!)`** | **`100.0%`** | **`100.0%`** | **`100.0%` (`600/600`)** | **`0.0%`** | **`270 us` (`0.270 ms`)** |

Because the learned `2.50 KiB` Hard-Veto Critic prunes `> 90%` of illegal branches at every step, even **zero-heuristic blind BFS** over cloned Blackboard bitboards solves 12-step OOD 3-key English puzzles with `100.0%` optimality and `0.0%` illegality in **`0.27 milliseconds`** on 1 CPU core.

---

## Pillar 3: Real TinyStories BPE-512 `hd_tm_v8` + Learned Veto Critic + Microsecond Rollout Search (`alien_ts_search.c`, `results_p3_summary.json`)

Loads the frozen **`5.1241 MiB`** pure-Tsetlin `hd_tm_v8` checkpoint (`../hd-tm/ckpt_v8_full_97_3_featonly_ep4.bin`, bit-exact verified at **`Val-100K LOSS_Q32 = 1454273956998537` = `1.224507 BPB`**, `35 us/tok` 1-core), trains two pure-Tsetlin coherence/anti-degeneration critics directly on `train_bpe512.u16` using **on-policy self-play greedy attractor negatives** (DAgger for Tsetlin Critics), and benchmarks horizontal receding-horizon rollout search (`M = 16, 32, 64` futures of `H = 8` tokens, committing `2` tokens/step) on held-out real TinyStories Val stories.

### Discovery During Pillar 3: Off-Policy Shift & Goodhart Bribery Under Search
1. **Additive Majority-Vote Reward Hacking:** When a critic combines positive `ALLOW` fluency clauses and negative `VETO` clauses via additive majority vote, `M = 32` rollout search discovers ultra-low-NLL loops (`0.85 bits/tok`) that trigger `8 ALLOW > 4 VETO` (`Rep3 = 53.5%`, `VetoPass = 99%`).
2. **Off-Policy Spurious Conjunction:** When trained only on synthetic mid-sentence paste loops (which have high NLL `> 3.5 bits/tok`), even an Asymmetric `HardVetoTM` (`1.5 KiB`, zero `ALLOW` clauses) learned `[HARD_VETO] :- Repeat4Gram AND NLL>3.5b` — completely missing real `0.73 bits/tok` on-policy greedy loops (`Greedy VetoPass = 100%`)!
3. **Fix — On-Policy Self-Play Tsetlin DAgger:** Replacing synthetic paste loops with actual on-policy `hd_tm_v8` greedy rollouts immediately dropped the spurious `NLL>3.5b` literal, decompiling to 4 crisp zero-override laws:
   ```prolog
   [1x HARD_VETO] :- NLL>3.5b AND NLL>4.5b AND NLL>6.0b
   [1x HARD_VETO] :- NLL>3.5b AND NLL>4.5b AND MaxNLL>7.5b AND MaxNLL>10b AND Spikes>=2
   [1x HARD_VETO] :- Repeat4Gram AND SpaceWords>=4
   [1x HARD_VETO] :- Repeat2Gram AND Repeat3Gram AND Repeat4Gram
   ```
   `Greedy(M=1)`'s `HardVeto` pass rate immediately plunged from `100.0%` -> **`35.0%`**, and horizontal rollout search dropped 3-gram repetition by **`25×–64×`** with **best-in-class fluency**!

### Benchmark 3A: Open-Ended TinyStories Continuation (50 Held-Out Real Val Stories, 48 Tokens)

| Decoder Arm (Frozen `5.12 MiB` `hd_tm_v8`, `0 FP`) | Mean NLL (`bits/tok`) | 3-Gram Rep% | 4-Gram Rep% | Dist-2% | HardVeto Pass% | 1-Core Latency / Story |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Greedy (M=1)` | `0.913` *(loop)* | `69.62%` | `66.87%` | `36.17%` | `35.00%` | `1.9 ms` (`39 us/tok`) |
| `Sample_T08 (M=1)` | `3.479` *(garbled)* | `4.75%` | `3.33%` | `97.40%` | `91.00%` | `1.6 ms` (`34 us/tok`) |
| `StepVeto_Top8 (M=1, 0 lookahead)` | `1.888` | `0.00%` | `0.00%` | `91.53%` | `100.00%` | `2.0 ms` (`42 us/tok`) |
| **`Rollout_SoftVote (M=32, H=8)`** *(on-policy)* | **`1.662`** | **`1.08%`** | **`0.29%`** | **`97.61%`** | `99.00%` | `196.5 ms` (`244 tok/s`) |
| `Rollout_HardVeto (M=16, H=8)` *(1.5 KiB, on-policy)* | `1.829` | `1.70%` | `0.54%` | `97.31%` | **`100.00%`** | `102.6 ms` (`468 tok/s`) |
| **`Rollout_HardVeto (M=32, H=8)`** *(1.5 KiB, on-policy)* | **`1.637`** | `2.75%` | `1.66%` | `96.63%` | **`100.00%`** | **`193.7 ms` (`248 tok/s`)** |

### Benchmark 3B: Zero-Fine-Tuning Hard Constrained Narrative Steering (40 Real Val Stories, 48 Tokens)

| Steering Arm (Weave Unseen Concept Token Naturally, `0 FP`) | Concept Hit% | Clean Joint Success% *(Hit + 0 Rep4 + Veto)* | Mean NLL (`bits/tok`) | 3-Gram Rep% | 1-Core Latency / Story |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Greedy (M=1)` | `10.00%` | `0.00%` | `0.911` | `70.05%` | `1.8 ms` |
| `Sample_T08 (M=1)` | `10.00%` | `5.00%` | `3.466` | `6.25%` | `1.6 ms` |
| **`Steer_SoftVote (M=32, H=8)`** | **`100.00%`** | **`97.50%`** | `1.859` | **`0.93%`** | `203.0 ms` (`236 tok/s`) |
| `Steer_HardVeto (M=16, H=8)` | `97.50%` | `92.50%` | `2.201` | `0.83%` | `101.8 ms` (`471 tok/s`) |
| **`Steer_HardVeto (M=32, H=8)`** | **`100.00%`** | **`95.00%`** | **`1.856`** | `1.40%` | **`197.4 ms` (`243 tok/s`)** |
| `Steer_HardVeto (M=64, H=8)` | **`100.00%`** | `87.50%` | **`1.681`** | `2.44%` | `381.7 ms` (`126 tok/s`) |

---

## Three-Gate Viability Suite (All Three Gates: `GO / GO / GO`)

Before investing in large-scale dataset/model training, this suite tested the three load-bearing gaps left untested by Pillars 1–3, each with a hard **GO / NO-GO** criterion:

| Viability Gate | Core Question | Hard GO Criterion | Achieved (Solo 1-Core) | Verdict |
| :--- | :--- | :--- | :--- | :---: |
| **Gate 1** (`bench_scale.c`, `results_gate1_scale.json`) | Does microsecond horizontal search survive cold DRAM at **25B params (`14.1 GiB`)**? | `< 150 us/tok` 1-core (`M=16 > 30–50 tok/s`) | **`40.27 us/tok`** Cold-Unif / **`38.43 us/tok`** Zipf (`M=16`: **`392.4 / 403.2 tok/s`**, `M=32`: **`199.4 / 206.1 tok/s`**) | **`GO`** |
| **Gate 2** (`alien_unified.c`, `results_gate2_unified.json`) | Can an Open-Slot Entity Blackboard eliminate character/fact drift on **100 real BPE-512 Val stories**? | Large drift drop while `NLL <= 1.75` & `Rep-3 < 2.5%` | Any-Drift **`86.0% -> 0.0%`** (`VetoOnly`, `NLL = 1.719`, `Rep-3 = 0.10%`) / **`1.0%`** (`Full`, `NLL = 1.730`, `Rep-3 = 0.18%`, `KeepNam +5.9 pp`) | **`GO`** |
| **Gate 3** (`alien_nl_reason.c`, `results_gate3_nl_reason.json`) | Does symbolic reasoning generalize zero-shot to **100% unseen names, unseen verbs, unseen distractors & mid-story retractions**? | `> 95%` OOD multi-hop QA AND `> 90%` legal, optimal retraction plans | 5-seed mean (`6,000` OOD queries + `1,000` 10–11 step puzzles): **`99.25%` OOD QA**, **`97.50%` legal & exact-optimal plans** (`11 us/puz`, `67.5 KiB`) | **`GO`** |

### Gate 1: Cold-DRAM Speed & Scaling (`bench_scale.c`, `results_gate1_scale.json`)
Allocates real `5 MiB`, `20 MiB`, `256 MiB`, `1.0 GiB`, `8.0 GiB`, and **`14.10 GiB` (`24.28B` params, `92,984` MoE buckets)** `hd_tm_v8` arenas (`0.0 MiB` swap verified via `/proc/self/smaps_rollup`, realistic `0.48%` fire rate + `6.24%` `pre4` pass rate):

| Scale (`Params`) | Buckets | Layout / Pages | 1c Cold-Unif `us/tok` | 1c Zipf-1.05 `us/tok` | `M=16` Rollout (`tok/s`, U / Z) | `M=32` Rollout (`tok/s`, U / Z) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| `4.96 MiB` (`8M`) | `32` | `AoS + 4K` | `32.70` | `32.68` | `446.0 / 462.1` | `238.3 / 231.9` |
| `19.87 MiB` (`33M`) | `128` | `AoS + 4K` | `34.17` | `34.16` | `451.4 / 480.7` | `232.4 / 239.8` |
| `1.00 GiB` (`1.72B`) | `6,594` | `AoS + 4K` | `39.23` | `37.49` | `387.5 / 405.0` | `196.7 / 206.9` |
| `8.00 GiB` (`13.78B`) | `52,758` | `AoS + 2M-THP` | `38.53` | `37.10` | `398.0 / 412.0` | `201.6 / 208.0` |
| `14.10 GiB` (`24.28B`) | `92,984` | `SoA + 4K` | `43.27` | `39.00` | `359.9 / 397.7` | `184.8 / 196.3` |
| `14.10 GiB` (`24.28B`) | `92,984` | `AoS + 4K` | `42.10` | `39.29` | `374.5 / 392.6` | `191.6 / 205.9` |
| **`14.10 GiB` (`24.28B`)** | **`92,984`** | **`AoS + 2M-THP`** | **`40.27`** | **`38.43`** | **`392.4 / 403.2`** | **`199.4 / 206.1`** |

Scaling footprint **`2,911×`** (`4.96 MiB -> 14.10 GiB`) adds only **`+7.57 us/tok`** (`+23%`) under worst-case uniform cold DRAM — because each routed MoE bucket's `pre4` filter fits in ~16 KiB of sequential L1/L2 prefetchable DRAM (`3.7×` under the `< 150 us/tok` GO bar).

### Gate 2: Unified Open-Slot Entity Blackboard + Frozen `5.12 MiB` `hd_tm_v8` (`alien_unified.c`, `results_gate2_unified.json`)
Attaches a lightweight `536 B` dynamic Open-Slot Entity Blackboard (`16` anonymous slots tracking `Active`, `Location`, `Gender/Pronoun`, `StoryEnded`) + modular pure-Tsetlin Critics (`FluencyVetoTM 1.50 KiB` + `BBVetoTM 0.75 KiB` = `2.25 KiB`, Val `TNR = 99.0%`) directly onto the frozen `5.12 MiB` `hd_tm_v8` generator across **100 held-out real TinyStories BPE-512 Val stories** (`48` tokens/story, solo core):

| Arm (`100` Real Val Stories, `0 FP`) | NLL (`b/tok`) | `Rep-3%` | `Ungrounded%` | `Restart%` | `PronounClash%` | **`AnyDrift%`** | `KeepAny%` | `KeepNam%` | `PCons%` | 1c `tok/s` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Human_Val_Ref` *(ground truth)* | `3.498` | `5.39%` | `14.0%` | `0.0%` | `8.0%` | `21.0%` | `86.0%` | `87.1%` | `88.0%` | — |
| `Greedy (M=1)` | `0.824` | `75.95%` | `20.0%` | `14.0%` | `20.0%` | `29.0%` | `34.0%` | `11.8%` | `72.0%` | `28,571` |
| `Sample_T08 (M=1)` | `3.369` | `6.22%` | `51.0%` | `12.0%` | `57.3%` | `80.0%` | `18.0%` | `12.9%` | `36.0%` | `32,258` |
| `P3_Rollout_HardVeto (M=32)` *(no EntityBB)* | `1.487` | `2.64%` | `67.0%` | `42.0%` | `58.7%` | `86.0%` | `29.0%` | `30.6%` | `38.7%` | `268.1` |
| **`Unified_BB_VetoOnly (M=32)`** *(Mech 1)* | **`1.719`** | **`0.10%`** | **`0.0%`** | **`0.0%`** | **`0.0%`** | **`0.0%`** | `30.0%` | `32.9%` | **`92.0%`** | `261.9` |
| **`Unified_BB_Full (M=32)`** *(Mech 1 + 2)* | **`1.730`** | **`0.18%`** | **`1.0%`** | **`0.0%`** | **`0.0%`** | **`1.0%`** | **`34.0%`** | **`36.5%`** | **`92.0%`** | `241.0` |

- **Key Architectural Finding:** Splitting critics cleanly into `FluencyVetoTM` (`32` bits) + `BBVetoTM` (`16` bits) eliminated feature cross-talk (`AnyDrift: 86.0% -> 0.0% / 1.0%`, `PronounConsistency: 38.7% -> 92.0%`, `Rep-3: 2.64% -> 0.10–0.18%`).
- **Closing the Entity-Reuse Seam with Blackboard-Native `hd_tm_v9` (`alien_unified_v9.c`, `results_v9_unified.json`):** Replacing the Blackboard-blind `v8` generator with the Blackboard-native **`5.1245 MiB` `hd_tm_v9`** (`ckpt_v9_bb_full_s2_ep4.bin`, `1.2048 BPB`, `+504 B` context-gated entity copy & anti-pointers) on the exact same 100 held-out TinyStories Val stories dramatically boosted active named-entity reuse across every single decoder arm while preserving `0.0%` drift and improving fluency (`-0.098` NLL):

| Arm (`100` Real Val Stories, `v9` vs Frozen `v8`, `0 FP`) | NLL (`b/tok`) | `Rep-3%` | `Ungrounded%` | `Restart%` | `PronounClash%` | **`AnyDrift%`** | `KeepAny%` | **`KeepNam%`** *(vs `v8`)* | `PCons%` | 1c `tok/s` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Human_Val_Ref` *(ground truth)* | `3.365` | `5.39%` | `14.0%` | `0.0%` | `8.0%` | `21.0%` | `86.0%` | `87.1%` | `88.0%` | — |
| `v9 Sample_T08 (M=1)` *(zero veto)* | `3.182` | `10.79%` | `47.0%` | `26.0%` | `30.7%` | `69.0%` | `56.0%` | **`51.8%`** *(`+38.8 pp`)* | `62.7%` | `32,258` |
| `v9 P3_Rollout_HardVeto (M=32)` *(no EntityBB veto)* | `1.525` | `1.64%` | `34.0%` | `35.0%` | `20.0%` | `59.0%` | `46.0%` | **`52.9%`** *(`+22.4 pp`)* | `73.3%` | `253.5` |
| `v9 Unified_BB_VetoOnly (M=32)` *(Mech 1)* | `1.621` | `0.10%` | `1.0%` | `0.0%` | `0.0%` | `1.0%` | `48.0%` | **`51.8%`** *(`+18.8 pp`)* | **`96.0%`** | `239.2` |
| **`v9 Unified_BB_Full (M=32)`** *(Mech 1 + 2)* | **`1.632`** *(`-0.098`)* | **`0.00%`** | **`0.0%`** | **`0.0%`** | **`0.0%`** | **`0.0%`** | **`58.0%`** *(`+24.0 pp`)* | **`67.1%`** *(`+30.6 pp`)* | **`94.7%`** | **`248.1`** |

### Gate 3: Open-Entity Defeasible NL Reasoning & Retraction Planning (`alien_nl_reason.c`, `results_gate3_nl_reason.json`)
Tests a **`67.5 KiB`** pure-Tsetlin open-vocabulary pipeline (`SlotBinderTM 66.0 KiB` + 4 Horn `RuleTM`s `512 B` + `SlotVetoTM 1.0 KiB`, trained in **`~0.39 s`** on 1 core) with **ZERO hardcoded entity dictionary** (dynamic FNV-1a binding to anonymous `Slot_0..Slot_15`), **ZERO OOD entity names**, **ZERO OOD verbs**, and **ZERO distractor-word cue list** — evaluated across **5 independent seeds** (`1,500` OOD QA episodes = `6,000` queries + `1,000` OOD 10–11 step planning puzzles with **3 simultaneous mid-story retractions**: key give + drop `"it"`, unlock -> re-lock, corridor collapse):

| Bench 3A: 100% Unseen-Name Multi-Hop Defeasible QA (`6,000` Queries, 5 Seeds) | `Q1` ObjLoc | `Q2` North (`2–6h`) | `Q3` Reach (`2–6h`) | `Q4` 0-Shot `CanGet` | **All Queries (5-Seed Mean)** | Latency / Ep |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Surface_Token_TM` *(no Open-Slot BB)* | `51.26%` | `51.73%` | `48.46%` | `50.00%` | `50.36%` | — |
| `Alien_NoRetract_K8` *(monotonic, no retraction)* | `49.47%` | `100.00%` | `38.06%` | `79.06%` | `66.65%` | — |
| `Alien_K1_Defeasible` *(1 tick only)* | `99.47%` | `50.00%` | `63.00%` | `33.93%` | `61.60%` | — |
| **`Alien_K8_Defeasible` (`67.5 KiB`, `5.83` avg ticks)** | **`99.47%`** | **`100.00%`** | **`99.27%`** | **`98.27%`** | **`99.25%`** *(min seed `96.25%`)* | **`157.8 us`** |

| Bench 3B: 100% Unseen-Name 10–11 Step Retraction Planning (`1,000` Puzzles, 5 Seeds) | Legal% | Solved% | **Exact Optimal% (5-Seed Mean)** | 1-Core `us/puz` |
| :--- | :---: | :---: | :---: | :---: |
| `Greedy_1Step (M=1)` | `10.50%` | `10.50%` | `2.60%` | `5.2 us` |
| `Alien_NoRetract_Guided (M=64)` *(stale facts)* | `0.00%` | `0.00%` | `0.00%` | `11.0 us` |
| **`Alien_Blind_VetoBFS (0_Heur)`** | **`97.50%`** | **`97.50%`** | **`97.50%`** *(4/5 seeds `100.0%`)* | **`11.4 us`** |
| **`Alien_Guided_VetoRollout (M=64)`** | **`97.50%`** | **`97.50%`** | **`97.50%`** *(4/5 seeds `100.0%`)* | **`11.0 us`** |

- **Zero-Shot Binder & Exact Logic Verification:** All 4 learned Horn `RuleTM`s converged to **`16/16` exact truth tables on 5/5 seeds**; `SlotBinderTM` (multi-granularity Abstract-Frame Subpool A + Full Subpool B) achieved **`99.68%`** OOD story accuracy and **`98.31%`** zero-shot accuracy on **100% unseen verbs + 100% unseen distractors**.

---

## Reproduce Everything

```bash
cd alien-tm

# Pillar 1: Relational Boolean Blackboard Lab (~15s)
python3 run_p1_suite.py

# Pillar 2: End-to-End Alien World-State LM + Veto + Microsecond Rollout Planning (~12s)
python3 run_p2_suite.py

# Pillar 3: Real TinyStories BPE-512 HD-TM v8 + On-Policy Veto Critics + Rollout Search (~80s)
python3 run_p3_suite.py

# Gate 1: Cold-DRAM Speed & Scaling Benchmark up to 14.1 GiB / ~25B Params (~3 min, requires >=16 GiB RAM)
python3 run_gate1_scale.py

# Gate 2: Unified Open-Slot Entity Blackboard + Frozen 5.12 MiB HD-TM v8 on 100 Real Val Stories (~70s)
python3 run_gate2_unified.py

# Gate 2 Follow-Up: Blackboard-Native 5.12 MiB HD-TM v9 on the exact same 100 Real Val Stories (~70s)
python3 run_v9_unified.py

# Gate 3: Open-Entity Defeasible NL Reasoning & 10-11 Step Retraction Planning (5 seeds, ~10s)
python3 run_gate3_nl_reason.py
```

