# Tsetlin-LM

Pure boolean/integer **Tsetlin Machine** character-level language modeling experiments — **zero floating-point weights and zero backpropagation at inference** — tested on the 6-phrase byte-level English corpus (`V = 24` chars, context `window = 8`).

## Experiment Progression (CPU, PyTorch 2.15.0+cpu)

| Version | Script | Architecture & Key Changes | Clauses | `T` / `s` | Peak Val Acc | Final Val Acc | Avg Lits/Clause | Runtime |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **v1** | `tsetlin_lm_v1_coalesced.py` | Coalesced TM (`[x, NOT x]`, 384 literals), shared clause pool with int16 weights `W` | 512 total | `20` / `5.0` | `54.8%` (ep 5) | `49.9%` (ep 6) | `1.0` | `29.9s` |
| **v2** | `tsetlin_lm_v2_multiclass.py` | Multi-Class TM: dedicated +1/−1 clauses per char, positive literals only (192), empty clauses suppressed, 5% Type-II subsampling | 64/class | `12` / `20.0` | `65.4%` (ep 6) | `65.4%` (ep 6) | `4.1` | `20.8s` |
| **v3** | `tsetlin_lm_v3_specificity_hardneg.py` | v2 + linear specificity weighting (`lit_count`) in `predict` + hard-negative mining in `step_sample` | 64/class | `12` / `20.0` | `76.7%` (ep 5) | `76.5%` (ep 6) | `4.1` | `33.4s` |
| **v4** | `tsetlin_lm_v4_single_seed.py` | Specificity-weighted training score (`_class_score_and_fire`), wake at most 1 empty clause per step to prevent cloning, 2× clauses | 128/class | `40` / `12.0` | `87.3%` (ep 4) | `84.0%` (ep 6) | `2.4` | `48.9s` |
| **v5** | `tsetlin_lm_v5_quadratic.py` | Quadratic integer specificity voting (`lit_count^2`), `n_states - 1` init, 8 epochs | 128/class | `160` / `16.0` | **`94.6%`** (ep 4) | `92.3%` (ep 8) | `2.6` | `61.4s` |

## Real TinyStories Stress Test (`roneneldan/TinyStories`, 120,000 chars, apples-to-apples True Lossless BPB)

| Version | Script | Key Changes | Clauses | Peak Top-1 | Top-3 | Best True BPB | Avg Lits | Sparse Footprint | Runtime |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **v6** | `tsetlin_lm_v6_tinystories.py` | Direct transfer of v5 (`lit_count^2`, `T=160`, `s=16.0`) to real TinyStories (`4000` steps × 6 epochs, byte `V=40`) | 5,120 (`40×128`) | `21.6%` (ep 2) | `33.0%` | `5.022` (`tau=10`) | `1.8` | `18.2 KB` rules (dense `200.0 KB`) | `108.6s` |
| **v7** | `tsetlin_lm_v7_tinystories.py` | Coalesced multi-scale TM: `O(W)` sparse eval, match-gated Type-I (no forgetting), signed `int8` `W` + class bias, hapax recycling, balanced multi-neg feedback (`54k` steps × 6 epochs, byte `V=40`) | 5,120 shared | `58.7%` (ep 5) | `77.9%` | `2.215` (`tau=40`) | `3.9` | `237.8 KB` full / `112.3 KB` pruned (`\|W\|>=3`, `2.222` BPB) | `200.9s` |
| **v8** | `tsetlin_lm_v8_recurrent.py` | 16-bit sticky TTL discourse/structural recurrent state (16 B SRAM) + 640 recurrent clauses + mutually exclusive 5-byte story-ring echo + 4-epoch frozen balanced Granmo calibration + pure-integer Top-4 sampler (byte `V=40`) | 5,120 loc + 640 rec | `60.3%` (FRZ 3) | `80.5%` | `2.028` (`tau=60`) | `3.9` | `303.6 KB` full / `156.0 KB` pruned (`\|W\|>=3`, `2.035` BPB) | `391.6s` |
| **v9** | `tsetlin_lm_v9_syntactic.py` | **Word-Boundary BPE-256 (`2.46 B/tok`, `W=6`)** + **unsupervised 24-bit boolean POS signatures** + skip-grams + 16-bit recurrent discourse state + 3-byte mutually exclusive story token echo + margin-gated pure-integer Top-4 sampler | 9,216 (`6144` loc + `1024` skip + `1024` syn + `1024` rec) | `38.8%` tok (`2.46 B/tok`) | `51.3%` tok | **`1.911`** (`tau=50`) | `2.7` | **`300.7 KB`** (`\|W\|>=4`, `1.932` BPB) / **`399.9 KB`** (`\|W\|>=3`, `1.927` BPB) | `383.1s` |

*(Reference exact n-gram ceilings on this exact `2,048`-byte val slice: byte unigram `4.237` BPB, byte 3-gram `2.180` BPB, byte 5-gram `2.463` BPB across 20,431 contexts.)*

## Highlight Output (v9 — BPE-256 Syntactic + Recurrent Tsetlin LM, 1.911 True BPB)

```text
Loaded 120,000 chars from HuggingFace roneneldan/TinyStories
Device: cpu | Word-Boundary BPE-256 (2.46 B/tok) | Train: 43,769 toks | Val: 4,872 toks | Prep: 5.0s
Clauses: 9,216 (6144 local + 1024 skip + 1024 syntactic + 1024 recurrent)
Phase1 Ep 1/6 | Tok-Top1:  31.9% | Tok-Top3:  43.9% | True BPB: 2.173 (tau=30, 871 toks/2048B) | w_echo=[120, 116, 111] |  62.2s
Phase1 Ep 2/6 | Tok-Top1:  35.5% | Tok-Top3:  47.1% | True BPB: 2.048 (tau=35, 871 toks/2048B) | w_echo=[97, 121, 117] | 117.6s
Phase1 Ep 3/6 | Tok-Top1:  35.6% | Tok-Top3:  48.5% | True BPB: 1.994 (tau=35, 871 toks/2048B) | w_echo=[91, 114, 120] | 169.7s
Phase1 Ep 4/6 | Tok-Top1:  36.4% | Tok-Top3:  49.6% | True BPB: 1.963 (tau=35, 871 toks/2048B) | w_echo=[79, 106, 93] | 219.9s
Phase1 Ep 5/6 | Tok-Top1:  37.5% | Tok-Top3:  48.9% | True BPB: 1.960 (tau=40, 871 toks/2048B) | w_echo=[75, 89, 92] | 268.7s
Phase1 Ep 6/6 | Tok-Top1:  38.5% | Tok-Top3:  49.9% | True BPB: 1.924 (tau=40, 871 toks/2048B) | w_echo=[71, 93, 75] | 317.1s
Phase2 FRZ 1/2 | Tok-Top1:  37.3% | Tok-Top3:  50.5% | True BPB: 1.922 (tau=50) | w_echo=[98, 107, 99] | 350.1s
Phase2 FRZ 2/2 | Tok-Top1:  38.8% | Tok-Top3:  51.3% | True BPB: 1.911 (tau=50) | w_echo=[90, 105, 86] | 383.1s

ESP32-S3 Footprint (9,211 active clauses, avg 2.7 lits, 16B state, 3B echo, 768B POS):
  Rules + BPE/POS tables:  68.4 KB
  Full int8 W (sparse):   1089.2 KB  (Total: 1157.6 KB)
  Pruned |W|>=3 (sparse): 331.4 KB  (Total: 399.9 KB) -> Top-1:  38.9% | Top-3:  51.0% | True BPB: 1.927 (tau=50)
  Pruned |W|>=4 (sparse): 232.3 KB  (Total: 300.7 KB) -> Top-1:  38.1% | Top-3:  50.9% | True BPB: 1.932 (tau=40)

--- Pure Boolean + Margin-Gated Integer Top-4 Generation (Zero Floats, Zero Backprop) ---
Prompt 'once upon a time, there was a little boy named max.'
  [GREEDY] -> once upon a time, there was a little boy named max. max loved to play and ran around the house.
Prompt 'once upon a time, there was a little girl named lily.'
  [INT-K4] -> once upon a time, there was a little girl named lily. she loved to play outside. she said, "i looked every day."

--- Standout Autonomously Discovered Rules ---
  [hits=1221, w=+68 -> '"' ] IF tok[-1]=='.' AND STATE[in_quote]          # Learned exact closing-quote punctuation!
  [hits= 879, w=+40 -> '"' ] IF tok[-1]=='!' AND STATE[past_first_sent]
  [hits= 352, w=+29 -> ' a'] IF tok[-3]==',' AND tok[-1]==' saw'          # Skip-gram: ", ___ saw" -> " a"
  [hits=2414, w=+47 -> 'ed'] IF SYN[-2:after('s')] AND SYN[-1:before('ed')]
```

## Highlight Output (v8 — Byte-Level Recurrent Bitwise State + Story Echo, 2.028 BPB)

```text
Prompt 'once upon a time, there was a little girl named lily. '
  [GREEDY] -> once upon a time, there was a little girl named lily. she loved to play with her to play. she was very happy to her mommy was very saw a picked to help her mommy, lily was so happy. sh
Prompt 'once upon a time, there was a little boy named max. '
  [GREEDY] -> once upon a time, there was a little boy named max. max was so happy to see and they played the boy named timmy. timmy was so happy. tim was sad because his back the ball and tried t

--- Sample Learned Recurrent State Boolean Rules ---
  [hits=1669, w=+47 -> 'g'] IF pos[-3]==' ' AND pos[-2]=='t' AND pos[-1]=='o' AND STATE[plural_subj]
  [hits=2446, w=+44 -> 'g'] IF pos[-2]=='i' AND pos[-1]=='n' AND STATE[long_word]
  [hits=1194, w=+35 -> 'n'] IF pos[-3]=='t' AND pos[-2]=='h' AND pos[-1]=='e' AND STATE[after_conj]
```

## Highlight Output (v5 — 6-Phrase Corpus, Quadratic Specificity Voting, 94.6% Val Acc)

```text
Epoch 4/8 | Val Acc:  94.6% | Avg Literals/Clause:  2.4 | Elapsed: 31.6s
Prompt 'pip runs' -> pip runs fast on the cardputer. the sun rosembehind s e b yiy liy imy hmy hmy hmy hmy hm
```

Full verbatim run logs for all nine iterations are saved in [`logs/`](logs/).

## Running Locally

```bash
pip install torch datasets
python3 tsetlin_lm_v5_quadratic.py        # 6-phrase byte-level corpus
python3 tsetlin_lm_v7_tinystories.py      # 120k TinyStories (byte-level coalesced TM)
python3 tsetlin_lm_v8_recurrent.py        # 120k TinyStories (byte-level recurrent state + story echo)
python3 tsetlin_lm_v9_syntactic.py        # 120k TinyStories (BPE-256 + unsupervised boolean POS + recurrent state)
```
