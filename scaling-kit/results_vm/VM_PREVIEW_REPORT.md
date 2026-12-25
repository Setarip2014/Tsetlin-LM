# Option B Scaling-Law Showdown Report

## 3×3 Scaling Grid — Held-Out Long-Document Eval (`W2048`)

| Tier | Tokens | Model | Size (MiB) | Overall BPB | Delayed-Recall BPB | Content BPB | Type 0 | Type 1 | Type 2 `cat3` | Train Time |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `14m` | `6m` | Tsetlin (0-FP) | 14.65 | **1.3999** | 1.5633 | 1.5833 | 179/300 | 67/300 | 152/300 (50.7%) | 126.4s |
| `64m` | `6m` | Tsetlin (0-FP) | 62.95 | **1.3566** | 1.5161 | 1.5393 | 201/300 | 78/300 | 156/300 (52.0%) | 144.8s |

### Scaling Slopes (`W2048`, log-log `d log(BPB) / d log(X)`, more negative = steeper scaling)

| Model | Data Slope @ 14m | Data Slope @ 64m | Data Slope @ 256m | Size Slope @ 6M | Size Slope @ 25M | Size Slope @ 100M |
|---|---:|---:|---:|---:|---:|---:|
| Tsetlin (0-FP) | — | — | — | -0.0216 | — | — |
| TF (FP32 parity) | — | — | — | — | — | — |
| TF (BF16 parity) | — | — | — | — | — | — |

## 3×3 Scaling Grid — Held-Out Long-Document Eval (`W4096`)

| Tier | Tokens | Model | Size (MiB) | Overall BPB | Delayed-Recall BPB | Content BPB | Type 0 | Type 1 | Type 2 `cat3` | Train Time |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `14m` | `6m` | Tsetlin (0-FP) | 14.65 | **1.4020** | 1.5698 | 1.5860 | 179/300 | 67/300 | 152/300 (50.7%) | 126.4s |
| `64m` | `6m` | Tsetlin (0-FP) | 62.95 | **1.3585** | 1.5222 | 1.5420 | 201/300 | 78/300 | 156/300 (52.0%) | 144.8s |

### Scaling Slopes (`W4096`, log-log `d log(BPB) / d log(X)`, more negative = steeper scaling)

| Model | Data Slope @ 14m | Data Slope @ 64m | Data Slope @ 256m | Size Slope @ 6M | Size Slope @ 25M | Size Slope @ 100M |
|---|---:|---:|---:|---:|---:|---:|
| Tsetlin (0-FP) | — | — | — | -0.0216 | — | — |
| TF (FP32 parity) | — | — | — | — | — | — |
| TF (BF16 parity) | — | — | — | — | — | — |

## 3×3 Scaling Grid — Held-Out Long-Document Eval (`W512`)

| Tier | Tokens | Model | Size (MiB) | Overall BPB | Delayed-Recall BPB | Content BPB | Type 0 | Type 1 | Type 2 `cat3` | Train Time |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `14m` | `6m` | Tsetlin (0-FP) | 14.65 | **1.4042** | 1.5908 | 1.5889 | 179/300 | 67/300 | 152/300 (50.7%) | 126.4s |
| `64m` | `6m` | Tsetlin (0-FP) | 62.95 | **1.3605** | 1.5416 | 1.5440 | 201/300 | 78/300 | 156/300 (52.0%) | 144.8s |

### Scaling Slopes (`W512`, log-log `d log(BPB) / d log(X)`, more negative = steeper scaling)

| Model | Data Slope @ 14m | Data Slope @ 64m | Data Slope @ 256m | Size Slope @ 6M | Size Slope @ 25M | Size Slope @ 100M |
|---|---:|---:|---:|---:|---:|---:|
| Tsetlin (0-FP) | — | — | — | -0.0217 | — | — |
| TF (FP32 parity) | — | — | — | — | — | — |
| TF (BF16 parity) | — | — | — | — | — | — |

## Idle 1-Core Cold-DRAM Autoregressive Decode Latency

| Tier | W | Tsetlin (0-FP) µs/tok | TF FP32 µs/tok | Speedup vs FP32 | TF BF16 µs/tok | Speedup vs BF16 |
|---|---|---:|---:|---:|---:|---:|
| `14m` | 512 | **43.73** | 1291.7 | **29.5×** | 1765.4 | **40.4×** |
| `14m` | 2048 | **73.08** | 3187.0 | **43.6×** | 3609.6 | **49.4×** |
| `14m` | 4096 | **110.36** | 6842.1 | **62.0×** | 6737.4 | **61.0×** |
| `64m` | 512 | **48.19** | 7089.7 | **147.1×** | 10624.2 | **220.5×** |
| `64m` | 2048 | **75.23** | 12087.5 | **160.7×** | 26471.3 | **351.9×** |
| `64m` | 4096 | **110.47** | 21770.8 | **197.1×** | 42241.8 | **382.4×** |
| `256m` | 512 | **69.28** | 31872.7 | **460.1×** | 42479.6 | **613.2×** |
| `256m` | 2048 | **95.22** | 56831.6 | **596.8×** | 93038.0 | **977.1×** |
| `256m` | 4096 | **133.43** | 91587.2 | **686.4×** | 144310.7 | **1081.5×** |
