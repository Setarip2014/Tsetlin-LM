# HD-TM (`v0` – `v8`): 100% Pure-Integer, Pure-Tsetlin High-Dimensional Language Models

A complete experimental series (`hd_tm.c` through `hd_tm_v8.c`) building **100% pure-integer (`0 FP`), pure-Tsetlin (`0 BPTT`, `0 backprop`, `0 Adam`, `0 shadow weights`)** language models over a 9-level balanced `SemFreq` binary tree on **TinyStories SentencePiece BPE-512** (`6.4M` train tokens / `100K` held-out Val tokens = `276,519` UTF-8 bytes).

## Non-Negotiable Verification Invariants (Enforced Across All Versions)
- **Zero Floating Point (`FP=0`):** `0` grep matches for `float|double|exp|log|tanh|sqrt` in every C99 kernel and `hd_luts.h`, and **`0` FP CPU instructions** verified via `objdump -d`.
- **True Cross-Entropy Scoring:** At every tree depth `d` with ground-truth bit `y in {0, 1}` and Q12 probability `q = sigl(vote) in [1, 4095]`, `pq = (y == 1) ? q : (4096 - q)` (verified via untrained CE sanity gate: `3.2547 BPB` inside `[2.879, 3.50]`).
- **Bit-Exact Determinism & Checkpoint Resume:** Verified identical `LOSS_Q32` and `WEIGHT_HASH` across repeated runs and checkpoint save/resume (`gate0*_verify.py`).

## Reference Floors (TinyStories BPE-512 Val-100K)
| Reference Baseline | Val-100K BPB |
| :--- | :---: |
| Uniform 9-bit | `3.2547` |
| Unigram | `2.8707` |
| Smoothed Bigram (`Dirichlet alpha=0.05`) | `1.6857` |
| Interpolated Trigram | `1.2159` |

---

## Architecture Progression (`v0` → `v5`)

| Version / Champion Arm | Key Upgrade | Footprint | Val-100K BPB | 1-Core Decode (`us/tok`) | Summary JSON |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`v0`** (`hd_D1024_ms_tol0`) | O(1) cyclic ring-buffer HV + multi-scale (`decay_sh=1,4`) + `tol=0` (`C=512, L=32`) | `159.75 KiB` | `2.3645` | `6.75` | `results_summary.json` |
| **`v1`** (`hd_v1_C1024_int4_D4096_fp100`) | `C=1024, L=16, int4`, Bayesian shrinkage `vv = (vote*vmul)/(vreg+nfires)`, 4-lit `pre4` | `287.50 KiB` | `1.9654` | `7.40` | `results_v1_summary.json` |
| **`v2`** (`v2_qg_cap48_k68_ep4`) | Unbundled multi-lag + depth-banded `C=2048` + Q12 gate + lateral inhibition (**beats Bigram `1.6857`**) | `287.00 KiB` | `1.6692` | `13.84` | `results_v2_summary.json` |
| **`v3`** (`v3_2lag_induct_ep6` / `C=8192`) | 3-head O(1) bitwise induction (`27 B`) + scaling curve (`C=2048 -> 8192`) | `287.03 KiB` / `1.12 MiB` | `1.5559` / `1.3789` | `14.02` / `52.91` | `results_v3_summary.json` |
| **`v4`** (`v4_B64_4gs_b1280_k799`, ep4/ep6) | `B=64` frequency-striped Bitwise MoE + `4gram_slow` + 4-head induction `H1..H4` (**beats Trigram `1.2159`**) | `17.94 MiB` | `1.1958` (ep4) / `1.1962` (ep6) | `22.86` | `results_v4_summary.json` |
| **`v5`** (`v5_B64_all_ep6`) | Dual-key routing (`Lag-0` + `Lag-1`) + `d0..4 int8` + always-on shared base trunk | `20.03 MiB` | **`1.1586`** | `35.21` | `results_v5_summary.json` |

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
1. **Story-Scoped `W=512` POPCNT Conceptual Retrieval (`hd_tm_v8.c`):** Adding 3 pure-integer POPCNT retrieval heads (`R_pred` state match, `R_ep` non-overlapping `W=8` episode Bloom match, `R_joint` joint disambiguation) over the full story window (`W=512`) reached **`43.4%` Top-1 / `49.1%` Top-8** precision at **`120`-token** mean distance for only **`+1.40 us/tok`** solo 1-core cost (`32.42` vs `31.02 us/tok`). Injecting the retrieved `HV[v_ret]`, earlier episode Bloom, and match-quality bits purely as zero-byte binary features into L2 (`--ret-vote 0`) pushed `5.12 MiB` to a new record of **`1.2245 BPB`** (`-0.0063` vs `1L_add`, `-0.0036` vs `v7`), whereas unconditional pointer votes (`--ret-vote 1`) suffered stochastic weight drift on `6.4M` tokens (`RET_d = +0.0098` to `+0.0109`).
2. **Routed Layer 2 Capacity Split (`hd_tm_v8.c`):** Reallocating `27%` (`73/27`) or `50%` (`50/50`) of a fixed `5.12 MiB` budget from L1 to a `d0..3`-routed L2 increased L2 residual lift (`-0.0159` -> `-0.0224` -> `-0.0392`), but starving L1 (`B1=16 -> 12 -> 8`) cost `+0.023` to `+0.077 BPB` — confirming the `97/3` L1-heavy ratio + POPCNT feature-only L2 critic as optimal at `5.12 MiB`.
3. **First Pure-Integer 2-Layer Tsetlin Win at Byte Parity (`hd_tm_v7_crisp.c`):** Replacing `v6`'s noisy majority-vote concept superposition (~65% bit SNR, forcing `tol=2` at `47.10 us/tok`) with zero-noise thermometer-coded L1 `d0..6` probabilities, unbundled `HV[v_pred]`, and exact zero-cancellation OR-Bloom firing masks (`W=8` 256-bit + `W=32` 512-bit) unlocked the fast `pre4 tol=0` path (`30.5–31.0 us/tok`, `1.55×` faster than `v6 tol=2`) and beat `v6_kill_1L_add` (`1.2308`).
4. **Pure-Integer Direct Feedback Alignment Works Without Backprop (`hd_tm_v7_dfa.c`):** Training 64 dedicated hidden binary bits `h[0..63]` via fixed random `{-1, +1}` feedback matrices (`B[511][64]`, pure adds/subs, zero multiplies) yielded **`-0.2300 BPB`** pure hidden-layer lift on a `lag0`-only L2 (`2.0385` vs `noH = 2.2686` on 600K tokens, `H_ent = 93.7%`, `0/64` dead bits) and **`-0.0051 BPB`** lift on full `4gram` (`1.2430` vs `noH = 1.2481`, `H_ent = 94.8%`, `0/64` dead bits).

---

## Reproducing

```bash
cd hd-tm

# 1. Fetch & tokenize TinyStories BPE-512 (reuses tracked spm_bpe512.model / semfreq_tree.bin / tok_rank.u16)
python3 prep_data.py

# 2. (Optional) Regenerate integer LUT header hd_luts.h
python3 gen_luts.py

# 3. Compile any kernel (example: v5 champion, v7 crisp/dfa, v8 POPCNT + routed L2)
gcc -std=c99 -O3 -march=native -Wall -Wextra -Werror -o hd_tm_v5 hd_tm_v5.c
gcc -std=c99 -O3 -march=native -Wall -Wextra -Werror -o hd_tm_v7_crisp hd_tm_v7_crisp.c
gcc -std=c99 -O3 -march=native -Wall -Wextra -Werror -o hd_tm_v7_dfa hd_tm_v7_dfa.c
gcc -std=c99 -O3 -march=native -Wall -Wextra -Werror -o hd_tm_v8 hd_tm_v8.c

# 4. Run Gate 0 verification (FP=0 source + objdump, untrained CE sanity, bit-exact determinism & checkpoint resume)
python3 gate0_v8_verify.py

# 5. Re-summarize saved benchmark JSONs
python3 summarize_v8.py
```

All individual experimental run logs (`results_*.json`) and version summaries (`results_*summary*.json`) are preserved in this directory.
