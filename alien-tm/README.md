# Alien-TM: Pure-Integer Reasoning Tsetlin Machines (`0 FP`, `0 Backprop`, `0 BPTT`, `0 Adam`)

> *"Stop trying to make a Tsetlin Machine imitate a 40-layer differentiable Transformer. Let it reason the way a massively parallel, learned discrete Boolean engine wants to reason."*

This research suite explores **three native "alien" reasoning primitives** for pure-integer Tsetlin Machines (`int8_t` TA automata, `uint64_t` bitboards, stochastic Type I / Type II updates, **0 floating-point CPU instructions**, **0 backprop/BPTT/Adam**):

1. **The Boolean Blackboard (Time Instead of Depth):** Running a tiny 1-layer relational clause bank recurrently over crisp bitboard state for `K` internal thought ticks until fixed point — trading vertical depth for microsecond recurrence.
2. **Reasoning by Veto (Hard Binary Constraint Satisfaction):** Pairing a fast intuitive generator with dedicated learned Tsetlin Veto Critics that reject impossible worlds with hard binary vetoes instead of smeared softmax probabilities.
3. **Speed as Intelligence (Microsecond Horizontal Rollout Tree Search):** Exploiting `~30,000+ tok/s` single-core CPU inference to clone compact state, simulate dozens of multi-step futures in milliseconds, prune violations with learned Boolean critics, and commit to verified trajectories.

---

## Hard Constraints Verified Across All 3 Pillars

| Binary | C99 Source | Source FP Regex Hits | `objdump -d` FP CPU Instructions | Bit-Exact Determinism |
| :--- | :--- | :---: | :---: | :---: |
| `bb_logic` | `bb_logic.c` | `0` | `0` | PASS (`0x2b36e8ab0e624351`) |
| `alien_world_lm` | `alien_world_lm.c` | `0` | `0` | PASS (`0x99b54ab1343b9638`, 3 seeds) |
| `alien_ts_search` | `alien_ts_search.c` (+ `../hd-tm/hd_tm_v8.c`, `hd_luts.h`) | `0` | `0` | PASS (`Val-100K LOSS_Q32 = 1454273956998537`, exact match to `1.224507 BPB`) |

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

## Reproduce Everything

```bash
cd alien-tm

# Pillar 1: Relational Boolean Blackboard Lab (~15s)
python3 run_p1_suite.py

# Pillar 2: End-to-End Alien World-State LM + Veto + Microsecond Rollout Planning (~12s)
python3 run_p2_suite.py

# Pillar 3: Real TinyStories BPE-512 HD-TM v8 + On-Policy Veto Critics + Rollout Search (~80s)
python3 run_p3_suite.py
```
