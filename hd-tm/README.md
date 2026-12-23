# HD-TM (`v0` – `v10`): 100% Pure-Integer, Pure-Tsetlin High-Dimensional Language Models

A complete experimental series (`hd_tm.c` through `hd_tm_v10_scale.c`) building **100% pure-integer (`0 FP`), pure-Tsetlin (`0 BPTT`, `0 backprop`, `0 Adam`, `0 shadow weights`)** language models over balanced `SemFreq` binary trees on **TinyStories SentencePiece BPE (`V = 512`, `4096`, `8192`)** (`17.42 MB` train / `276.5 KB` held-out Val).

## Non-Negotiable Verification Invariants (Enforced Across All Versions)
- **Zero Floating Point (`FP=0`):** `0` grep matches for `float|double|exp|log|tanh|sqrt` in every C99 kernel and header (`hd_luts.h`, `stream_bb512.h`, `stream_bb_dyn.h`), and **`0` FP CPU instructions** verified via `objdump -d` mnemonic column inspection.
- **True Cross-Entropy Scoring:** At every tree depth `d` with ground-truth bit `y in {0, 1}` and Q12 probability `q = sigl(vote) in [1, 4095]`, `pq = (y == 1) ? q : (4096 - q)` (verified via untrained CE sanity gate across `V = 512 / 4096 / 8192`).
- **Bit-Exact Determinism & Checkpoint Resume:** Verified identical `LOSS_Q32` and `WEIGHT_HASH` across repeated runs, checkpoint save/resume, AND multi-core sharded training (`T = 1` and `T = 4`).

## Reference Floors (TinyStories Held-Out Val, Identical `276.5 KB` UTF-8 Split)
| Vocab / Tree Depth | Train Tokens (`Val Tokens`, `B/tok`) | Uniform | Unigram | Smoothed Bigram (`Dirichlet alpha=0.05`) | Interpolated Trigram |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`BPE-512`** (`d = 9`) | `6,400,000` (`100,000`, `2.765 B/tok`) | `3.2547` | `2.8707` | `1.6857` | `1.2159` |
| **`BPE-4096`** (`d = 12`) | `4,358,373` (`69,343`, `3.982 B/tok`) | `3.0138` | `2.1433` | `1.2881` | — |
| **`BPE-8192`** (`d = 13`) | `4,183,501` (`67,140`, `4.113 B/tok`) | `3.1613` | `2.0640` | `1.2711` | — |

---

## Architecture Progression (`v0` → `v10`)

| Version / Champion Arm | Key Upgrade | Footprint | Val BPB | 1-Core Decode (`us/tok` / `us/B`) | Summary JSON |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`v0`** (`hd_D1024_ms_tol0`) | O(1) cyclic ring-buffer HV + multi-scale (`decay_sh=1,4`) + `tol=0` (`C=512, L=32`) | `159.75 KiB` | `2.3645` | `6.75` / `2.44` | `results_summary.json` |
| **`v1`** (`hd_v1_C1024_int4_D4096_fp100`) | `C=1024, L=16, int4`, Bayesian shrinkage `vv = (vote*vmul)/(vreg+nfires)`, 4-lit `pre4` | `287.50 KiB` | `1.9654` | `7.40` / `2.68` | `results_v1_summary.json` |
| **`v2`** (`v2_qg_cap48_k68_ep4`) | Unbundled multi-lag + depth-banded `C=2048` + Q12 gate + lateral inhibition (**beats Bigram `1.6857`**) | `287.00 KiB` | `1.6692` | `13.84` / `5.01` | `results_v2_summary.json` |
| **`v3`** (`v3_2lag_induct_ep6` / `C=8192`) | 3-head O(1) bitwise induction (`27 B`) + scaling curve (`C=2048 -> 8192`) | `287.03 KiB` / `1.12 MiB` | `1.5559` / `1.3789` | `14.02` / `52.91` | `results_v3_summary.json` |
| **`v4`** (`v4_B64_4gs_b1280_k799`, ep4) | `B=64` frequency-striped Bitwise MoE + `4gram_slow` + 4-head induction `H1..H4` (**beats Trigram `1.2159`**) | `17.94 MiB` | `1.1958` | `22.86` / `8.27` | `results_v4_summary.json` |
| **`v5`** (`v5_B64_all_ep6`) | Dual-key routing (`Lag-0` + `Lag-1`) + `d0..4 int8` + always-on shared base trunk | `20.03 MiB` | **`1.1586`** | `35.21` / `12.73` | `results_v5_summary.json` |
| **`v8`** (`v8_full_97_3_featonly`) | `97/3` Crisp L2 + `W=512` POPCNT conceptual retrieval features (`--ret-vote 0`) | `5.1241 MiB` | `1.2245` | `32.42` / `11.72` | `results_v8_summary.json` |
| **`v9`** (`v9_full_bb_full_s2`) | **Blackboard-Native Generator**: `StreamEntityBB` into L2 + `504 B` context-gated entity copy & anti-pointers (**beats Trigram `1.2159` at `5.12 MiB`!**) | **`5.1245 MiB`** | **`1.2048`** | `33.10` / `11.97` | `results_v9_full_bb_full_s2.json` |
| **`v10`** (`v10_full_V8192_B16_Lf512`) | **`V=8192`** 3-Tier Factored Leaf Pool (`5.3×` smaller than naive `36.6 MiB`) + `StreamEntityBB` + 4-core deterministic sharded training | **`6.867 MiB`** | **`1.2157`** | **`23.55` / `5.73`** | `results_v10_scale.json` |
| **`v10`** (`v10_full_V8192_B64_Lf512`) | **`V=8192` `B=64`** Factored Leaf Pool + `StreamEntityBB`, trained 4 epochs in `208s` on 4 cores (`80.4 ktok/s`) | `21.774 MiB` | **`1.1648`** *(ep3 `1.1608`)* | **`29.18` / `7.10`** | `results_v10_scale.json` |

---

## Blackboard-Native Generator (`hd_tm_v9.c` + `stream_bb512.h`, `5.12 MiB`, `6.4M × 4ep`)

Feeds the strictly causal `560 B` Open-Slot Entity Blackboard (`StreamEntityBB`: active primary/secondary/recent entities, multi-token name continuation state, dominant gender/pronoun, role nouns, story-boundary reset) directly into Layer 2's crisp feature vector AND wires 7 subtree-gated context-conditioned pointers (`504 B`: `CONT`, `PRIM`, `SEC`, `REC`, `ROLE`, `PRON`, plus anti-pointer `SUPPRESS` penalizing ungrounded names & pronoun clashes) directly into logits during training and generation:

| Arm (`5.12 MiB` Budget, `6.4M × 4ep`, Solo 1c Eval) | Exact Bytes (`MiB`) | `BB` Bytes | Val-100K BPB | `Δ vs v8` | `Δ vs Trigram (1.2159)` | `d0..6` | `d7..8` | `L2 Δ` | Solo 1c (`us/tok`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v8_full_97_3_featonly` *(blind to EntityBB)* | `5,372,964` (`5.1241`) | `0 B` | `1.2245` | `0.0000` | `+0.0086` | `1.0387` | `0.1858` | `-0.0159` | `32.42` |
| `v9_full_bb_featonly` *(BB features in L2 only)* | `5,372,964` (`5.1241`) | `0 B` | `1.2235` | `-0.0010` | `+0.0076` | `1.0392` | `0.1843` | `-0.0209` | `33.29` |
| `v9_full_bb_full_s3` *(L2 BB + `504 B` ptrs, `sh=3`)* | `5,373,468` (`5.1245`) | `504 B` | `1.2157` | `-0.0089` | **`-0.0002`** | `1.0418` | **`0.1739`** | `-0.0396` | `32.75` |
| **`v9_full_bb_full_s2`** *(L2 BB + `504 B` ptrs, `sh=2`)* | **`5,373,468` (`5.1245`)** | **`504 B`** | **`1.2048`** | **`-0.0197`** | **`-0.0111`** | **`1.0303`** | `0.1745` | `-0.0239` | **`33.10`** |

- **Milestone:** First pure-integer `~5 MiB` model to **beat the `1.2159` Interpolated Trigram floor** (`1.2048 BPB`, `1/4` of `v4`'s `17.94 MiB`) for just **`+504 B`** and **`+0.68 us/tok`**. Multi-token name continuation (`CONT`) hit **`81.1%` precision** (`3,881 / 4,788`), while anti-pointer `SUPPRESS` achieved **`98.0%` conflict precision** (`27 / 1,344` false positives).
- **100-Story Generation Impact:** Welding `hd_tm_v9` into Gate 2 (`../alien-tm/alien_unified_v9.c`) jumped active named-entity reuse (`KeepNam`) from **`36.5%` (`v8`) -> `67.05%` (`v9`, `+30.6 pp`)** with **`0.0%` AnyDrift**, **`0.00%` Rep-3**, **`94.7%` Pronoun Consistency**, and **`-0.098` better NLL (`1.632` vs `1.730`)** at `248.1 tok/s` solo-core.

---

## Vocab Scaling (`V = 512 / 4096 / 8192`), Factored Leaf Pools & Multi-Core Sharded Training (`hd_tm_v10_scale.c`, `results_v10_scale.json`)

Solves the two bottlenecks blocking multi-hundred-million-token training:
1. **3-Tier Factored Leaf Pool (`d9..12`):** Keeps `d0..4` (`int8`), `d5..6` (`int4`), `d7..8` (`int4`) dual-key routed (`B = 16` or `64`), while routing `d9..12` (`3,584` nodes at `V=4096`; `7,680` nodes at `V=8192`) to a single shared factored leaf clause pool (`B_leaf = 1, C_leaf = 512, L = 16`) + per-leaf `int8` prior bias (`leaf_bias[7680]`). Cuts `V=8192, B=16` footprint from `36.6 MiB` naive to **`6.867 MiB`** (`5.3×` smaller) and `B=64` to **`21.774 MiB`**, while atomicizing `105` names and `102` role nouns (`stream_bb_dyn.h`, vs `9/9` at `V=512`).
2. **Two-Phase Deterministic Bucket-Sharded `-pthread` Training:** Phase 1 evaluates `S` corpus shards read-only in parallel and pre-gathers firing clause bits into per-owner queues `Q[owner][shard]`; Phase 2 drains queues strictly in shard order `0..S-1` with **owner-exclusive write partitioning** (`b % T == tid` for L1 buckets, disjoint clause slice `[c_lo, c_hi)` for shared leaf pool, `slot % T == tid` for `leaf_bias`). **Zero locks, zero atomics, zero races, 100% bit-exact deterministic** across repeated runs (`results_v10_gate0.json`).

### Full 4-Epoch Cross-Vocab Showdown (Identical `17.42 MB` Train / `276.5 KB` Val Text, 4 Cores)
| Arm (`hd_tm_v10_scale`, `0 FP`, `T=4`) | Vocab (`d`) | `BB` | Footprint (`MiB`) | Val BPB | `Δ vs Own Bigram` | `d0..6` | `d7..8` | `d9+` | 1c Decode (`us/tok` / `us/B`) | 4c Train (`tok/s` / `KB/s`, Wall) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v10_full_V512_B16_BB1` | `512` (`9`) | `1` | `4.969` | `1.2387` | `-0.4470` *(vs `1.6857`)* | `1.0536` | `0.1851` | `0.0000` | `19.16` / `6.93` | `115,357` / `306.6` (`221.9s`) |
| `v10_full_V4096_B16_Lf512` | `4096` (`12`) | `1` | `5.864` | `1.2282` | `-0.0599` *(vs `1.2881`)* | `0.8741` | `0.1667` | `0.1875` | `27.05` / `6.79` | `94,695` / `369.5` (`184.1s`) |
| `v10_full_V8192_B16_Lf512_noBB` | `8192` (`13`) | `0` | `6.867` | `1.2410` | `-0.0301` *(vs `1.2711`)* | `0.8442` | `0.1703` | `0.2265` | `24.24` / `5.90` | `94,914` / `385.9` (`176.3s`) |
| **`v10_full_V8192_B16_Lf512`** | **`8192` (`13`)** | **`1`** | **`6.867`** | **`1.2157`** | **`-0.0554`** *(beats `1.2159`!)* | `0.8415` | `0.1632` | `0.2111` | **`23.55` / `5.73`** | `91,653` / `372.6` (`182.6s`) |
| **`v10_full_V8192_B64_Lf512`** | **`8192` (`13`)** | **`1`** | `21.774` | **`1.1648`** *(ep3 `1.1608`)* | **`-0.1063`** | **`0.8011`** | **`0.1520`** | `0.2117` | `29.18` / `7.10` | `80,433` / `327.0` (`208.1s`) |

- **Vocab × EntityBB Synergy:** At `V=8192`, turning on `StreamEntityBB` (`728 B`) drops Val BPB by **`-0.0253`** (`1.2410 -> 1.2157`, **`2.0×`** larger than `V=512`'s `-0.0128`), with **`-0.0154 BPB`** directly in the `d9..12` leaf tree where `105` names and `102` roles are single atomic tokens! Meanwhile `V=8192` decodes **`1.21×` faster per byte** (`5.73` vs `6.93 us/B`) and trains **`1.22×` faster per byte** (`373` vs `307 KB/s`) because the corpus shrinks by `34.6%` in token count.

### Idle Multi-Core Scaling & 16-Core / 200M-Token Projection (`V=8192`, `600K × 2ep`)
| Arm (`V=8192`) | Buckets (`MiB`) | Threads (`T`) | Shards (`S`) | `bt` | Throughput (`tok/s`) | Speedup vs `T=1` | Val BPB | 1c Decode (`us/tok`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v10_mc_V8192_B16_T1` | `16` (`6.87`) | `1` | `1` | `256` | `21,610` | `1.00×` | `1.3801` | `24.43` |
| `v10_mc_V8192_B16_T2` | `16` (`6.87`) | `2` | `2` | `128` | `43,139` | **`2.00×`** | `1.3809` | `24.97` |
| **`v10_mc_V8192_B16_T4`** | `16` (`6.87`) | `4` | `4` | `128` | **`72,613`** | **`3.36×`** | **`1.3763`** | `26.76` |
| `v10_mc_V8192_B16_T4_bt64` | `16` (`6.87`) | `4` | `4` | `64` | `66,652` | `3.08×` | `1.3832` | `26.59` |
| `v10_mc_V8192_B16_T4_S16` | `16` (`6.87`) | `4` | `16` | `128` | `68,298` | `3.16×` (`94.1%` eff) | `1.4376`* | `26.06` |
| `v10_mc_V8192_B64_T1` | `64` (`21.77`) | `1` | `1` | `256` | `17,831` | `1.00×` | `1.3761` | `30.74` |
| **`v10_mc_V8192_B64_T4`** | `64` (`21.77`) | `4` | `4` | `128` | **`61,977`** | **`3.48×`** | **`1.3676`** | `31.02` |

*\*Note: `S=16` at `bt=128` (`2,048` batch tokens per sync) shows cold-start lag on `600K` tokens (`37.5K` toks/shard); on a 16-core run, setting `bt=32` matches `T=4 bt=128`'s exact `512`-token sync cadence.*
- **Verified 16-Core / 200M-Token Projection:** Using the conservative 600K-cold-start 4-core rates (`72.6 / 62.0 ktok/s`) × `0.941` measured 16-shard efficiency × `0.85` NUMA/DRAM haircut yields **`~232 ktok/s` (`B=16`) / `~198 ktok/s` (`B=64`)** -> **`0.24–0.28 hours` (`14–17 min`) per 200M-token epoch (`~1.12 hours` for 4 epochs of 200M tokens = `823 MB` of English text)** on a single 16-core CPU (`~0.86 hours` at sustained full-4ep `80.4 ktok/s` throughput).

---

## Multi-Layer & Retrieval Showdown (`v6`, `v7` & `v8`, Exact Size-Matched `<= 5.1241 MiB`, `6.4M × 4ep`)

All runs below are verified bit-exact with uncontended solo 1-core decode timing (`results_v6_summary.json`, `results_v7_summary.json`, `results_v8_summary.json`):

| Arm | Architecture | Exact Bytes (`MiB`) | Val-100K BPB | `Δ vs 1L_add` | `d0..6` | `d7..8` | Solo 1c (`us/tok`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v8_full_97_3_featonly`** | **`v8` `97/3` Crisp L2 + `W=512` POPCNT features only (`--ret-vote 0`, `l2_top_i8=1`)** | `5,372,964` (`5.1241`) | **`1.2245`** | **`-0.0063`** | **`1.0387`** | `0.1858` | `32.42` |
| **`v7_full_crisp_skip_ind`** | `v7` #1 Crisp Unbundled L2 + Lag-0 skip (`--l1-loss-mode 0 --crisp-use-ind 1`) | `5,372,964` (`5.1241`) | **`1.2281`** | **`-0.0026`** | `1.0405` | `0.1876` | `31.02` |
| **`v7_full_crisp_pure_ind`** | `v7` #1 Pure Crisp Unbundled L2 (zero raw tokens in L2, `--l1-loss-mode 0`) | `5,372,964` (`5.1241`) | **`1.2286`** | **`-0.0022`** | `1.0425` | `0.1861` | `30.48` |
| `v6_kill_1L_add` | 1-Layer `v5` + damped additive raw-token trunk (`--trunk-additive 1`) | `5,372,964` (`5.1241`) | `1.2308` | `0.0000` | `1.0443` | `0.1865` | `27.95` |
| `v7_full_crisp_pure_jnt` | `v7` #1 Pure Crisp Unbundled L2 (joint residual `--l1-loss-mode 1`) | `5,372,964` (`5.1241`) | `1.2310` | `+0.0002` | `1.0460` | `0.1850` | `29.64` |
| `v6_kill_2L_tol2` | `v6` 2-Layer noisy L1-ID concept bundle (`tol=2`) | `5,372,964` (`5.1241`) | `1.2336` | `+0.0029` | `1.0490` | `0.1847` | `47.10` |
| `v8_full_97_3_popcnt` | `v8` `97/3` Crisp L2 (`int4`) + `W=512` POPCNT feat+vote (`--ret-vote 1`) | `5,357,146` (`5.1090`) | `1.2353` | `+0.0045` | `1.0484` | `0.1869` | `35.38` |
| `v6_kill_2L_tol0` | `v6` 2-Layer noisy L1-ID concept bundle (`tol=0`) | `5,372,964` (`5.1241`) | `1.2412` | `+0.0104` | `1.0560` | `0.1851` | `31.29` |
| `v8_full_73_27_d03_featonly` | `v8` `73/27` Routed L2 (`B2=16×512`, `d0..3`) + `W=512` POPCNT feat-only | `5,357,092` (`5.1089`) | `1.2422` | `+0.0114` | `1.0556` | `0.1866` | `40.36` |
| `v6_kill_1L_v5` | 1-Layer `v5` baseline (shared-denom trunk) | `5,372,964` (`5.1241`) | `1.2425` | `+0.0117` | `1.0556` | `0.1869` | `27.08` |
| `v7_full_dfa_4gram` | `v7` #3 Pure-Integer DFA (`H=64` hidden bits, `B[511][64]` `{-1,+1}`, `4gram` L2) | `5,370,660` (`5.1219`) | `1.2430` | `+0.0122` | `1.0570` | `0.1860` | `39.96` |
| `v8_full_73_27_d03_noret` | `v8` `73/27` Routed L2 (`B2=16×512`, `d0..3`, POPCNT OFF) | `5,357,092` (`5.1089`) | `1.2457` | `+0.0149` | `1.0601` | `0.1856` | `38.28` |
| `v8_full_73_27_d03_popcnt` | `v8` `73/27` Routed L2 (`B2=16×512`, `d0..3`) + `W=512` POPCNT feat+vote | `5,357,146` (`5.1090`) | `1.2467` | `+0.0159` | `1.0637` | **`0.1830`** | `40.82` |
| `v8_full_50_50_d03_popcnt` | `v8` `50/50` Routed L2 (`B2=16×1024`, `d0..3`) + `W=512` POPCNT feat+vote | `5,357,146` (`5.1090`) | `1.2886` | `+0.0578` | `1.0970` | `0.1916` | `44.16` |

### Key Multi-Layer & Retrieval Findings
1. **Story-Scoped `W=512` POPCNT Conceptual Retrieval (`hd_tm_v8.c`):** Adding 3 pure-integer POPCNT retrieval heads (`R_pred` state match, `R_ep` non-overlapping `W=8` episode Bloom match, `R_joint` joint disambiguation) over the full story window (`W=512`) reached **`43.4%` Top-1 / `49.1%` Top-8** precision at **`120`-token** mean distance for only **`+1.40 us/tok`** solo 1-core cost (`32.42` vs `31.02 us/tok`). Injecting the retrieved `HV[v_ret]`, earlier episode Bloom, and match-quality bits purely as zero-byte binary features into L2 (`--ret-vote 0`) pushed `5.12 MiB` to `1.2245 BPB` (`-0.0063` vs `1L_add`, `-0.0036` vs `v7`), whereas unconditional pointer votes (`--ret-vote 1`) suffered stochastic weight drift on `6.4M` tokens (`RET_d = +0.0098` to `+0.0109`).
2. **Routed Layer 2 Capacity Split (`hd_tm_v8.c`):** Reallocating `27%` (`73/27`) or `50%` (`50/50`) of a fixed `5.12 MiB` budget from L1 to a `d0..3`-routed L2 increased L2 residual lift (`-0.0159` -> `-0.0224` -> `-0.0392`), but starving L1 (`B1=16 -> 12 -> 8`) cost `+0.023` to `+0.077 BPB` — confirming the `97/3` L1-heavy ratio + POPCNT feature-only L2 critic as optimal at `5.12 MiB`.
3. **First Pure-Integer 2-Layer Tsetlin Win at Byte Parity (`hd_tm_v7_crisp.c`):** Replacing `v6`'s noisy majority-vote concept superposition (~65% bit SNR, forcing `tol=2` at `47.10 us/tok`) with zero-noise thermometer-coded L1 `d0..6` probabilities, unbundled `HV[v_pred]`, and exact zero-cancellation OR-Bloom firing masks (`W=8` 256-bit + `W=32` 512-bit) unlocked the fast `pre4 tol=0` path (`30.5–31.0 us/tok`, `1.55×` faster than `v6 tol=2`) and beat `v6_kill_1L_add` (`1.2308`).
4. **Pure-Integer Direct Feedback Alignment Works Without Backprop (`hd_tm_v7_dfa.c`):** Training 64 dedicated hidden binary bits `h[0..63]` via fixed random `{-1, +1}` feedback matrices (`B[511][64]`, pure adds/subs, zero multiplies) yielded **`-0.2300 BPB`** pure hidden-layer lift on a `lag0`-only L2 (`2.0385` vs `noH = 2.2686` on 600K tokens, `H_ent = 93.7%`, `0/64` dead bits) and **`-0.0051 BPB`** lift on full `4gram` (`1.2430` vs `noH = 1.2481`, `H_ent = 94.8%`, `0/64` dead bits).

---

## Reproducing

```bash
cd hd-tm

# 1. Fetch & tokenize TinyStories BPE-512, BPE-4096, and BPE-8192 (reuses tracked SPM models/trees/morph tables)
python3 prep_data.py
python3 prep_data_vscale.py

# 2. (Optional) Regenerate integer LUT header hd_luts.h
python3 gen_luts.py

# 3. Compile latest kernels (v9 Blackboard-Native, v10_scale Factored-Leaf Multi-Core)
gcc -std=c99 -O3 -march=native -Wall -Wextra -Werror -o hd_tm_v9 hd_tm_v9.c
gcc -std=c99 -O3 -march=native -pthread -Wall -Wextra -Werror -o hd_tm_v10_scale hd_tm_v10_scale.c

# 4. Run Gate 0 verification (FP=0 source + objdump, untrained CE sanity, bit-exact determinism)
python3 run_v9.py --gate0
python3 run_v10_scale.py --gate0

# 5. Run v10_scale idle multi-core scaling and full 4-epoch cross-vocab showdown
python3 run_v10_scale.py --mc
python3 run_v10_scale.py --vocab 0 1 2 3 4
python3 run_v10_scale.py --merge
```

All individual experimental run logs (`results_*.json`) and version summaries (`results_*summary*.json`, `results_v10_scale.json`) are preserved in this directory.
