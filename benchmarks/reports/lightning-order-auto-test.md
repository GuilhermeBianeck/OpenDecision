# Sub-Linear Option-Order Invariance Report — `lightning` (`--order-averaging auto`)

- **Generated:** `2026-12-30T14:51:59.364405+00:00`
- **Checkpoint:** `Ggabc/h2o-lightning-4b-v2.0.6-mlx-4bit` @ `bc1df1f5d81834489f2c6ff1dc6cd2c02412d702`
- **Runtime & host:** `mlx-lm (affine-4bit-group64)` (`two_way=True`, `cygnet-trimmed-v2`, `max_length=8192`, bundled `lightning.json` calibration profile), arm64 (`macOS-26.6.1-arm64-arm-64bit`, 16 GB Apple M5), isolated single-model process
- **Configuration:** `permutations="auto"` (`--order-averaging auto --order-cutoff 0.35`): single-pass fast path when Pass-1 top-two probability margin `margin_1 >= 0.35`, and symmetric 2-pass exact reversal (`[0, ..., K-1]` + `[K-1, ..., 0]`) when `margin_1 < 0.35` (`0` generated tokens; ordered ordinal `score` rubrics and `statement` claims stay 1-pass)

## 1. Option-Order Invariance (`opendecision consistency --split all`, `n = 352` choice cases)

Companion artifact: [`consistency/lightning-all-auto.json`](consistency/lightning-all-auto.json) (`--calibration none`, `3` reordered permutations per base choice case = `1,056` reordered pairs).

| Mode | Cases (`all`) | Flips (`all`) | Flip rate ↓ | Mean TV ↓ | Max TV ↓ | Pass-2 share (`352` base choices) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `order_averaging=1` (single-pass) | 352 | 20 / 352 | 5.68 % | 0.0322 | 0.2222 | 0 / 352 (0.00 %) |
| `order_averaging=2` (`v0.2.0` cyclic `K=2`) | 352 | 2 / 352 | 0.57 % | 0.0209 | 0.2345 | 352 / 352 (100.00 %) |
| **`order_averaging="auto"` (`order_cutoff=0.35`)** | **352** | **1 / 352** | **0.28 %** | **0.0262** | **0.1516** | **38 / 352 (10.80 %)** |

- **Target gate (`flip_rate <= 1.0 %`):** **`0.28 %`** (`1 / 352`, **95.0 % flip reduction** vs `5.68 %` single-pass, while skipping Pass 2 on **`89.20 %`** of base choice cases).
- **Test-split `option_rotation` perturbation (`n = 94` pairs):** **`100.00 %` choice stability (`94 / 94`, `0` flips)**, `mean_total_variation = 0.0138`, `objective_accuracy_delta = 0.0000` (vs `91.49 %` stability and `-0.0161` delta at `order_averaging=1`).
- **Coherence probes (`lightning-all-auto.json`):** negation gap `0.0304` mean / `0.0098` median (`98.0 %` both-sides right), clone mass error `0.0285` vs `0.1517` uniform baseline, partition additivity gap `0.0657` (`+55.1 %` coherence gain over uniform).

## 2. `core.jsonl` `test` Split Quality & Timing (`1,726` rows / `1,158` objective)

Dataset SHA-256: `43c4923ea72329e0f060e88cfb10f7418e89551e29deee5edb1fef7bbeaed5a4` (`batch_size=1`).

| Metric | `order_averaging=1` (`calibrated`) | `order_averaging=2` (`v0.2.0` `k2`) | **`order_averaging="auto"` (`cutoff=0.35`)** |
| --- | ---: | ---: | ---: |
| **Objective accuracy (`1,158`)** ↑ | 0.9465 (`1,096 / 1,158`) | 0.9447 | **0.9551 (`1,106 / 1,158`)** |
| **Balanced accuracy** ↑ | 0.9498 | 0.9358 | **0.9622** |
| **Macro F1** ↑ | 0.9576 | 0.9452 | **0.9700** |
| **ECE (calibrated / uncalibrated)** ↓ | 0.0158 / 0.1067 | — / 0.1125 | **0.0130** / 0.1140 |
| **Brier score (calibrated / uncalibrated)** ↓ | 0.0810 / 0.1027 | — / 0.1179 | **0.0774** / 0.0997 |
| **NLL (calibrated / uncalibrated)** ↓ | 0.1579 / 0.2362 | — / 0.2660 | **0.1531** / 0.2328 |
| **Ordinal exact level (`216`)** ↑ | **0.9583** | 0.8519 | **0.9583** |
| **Warm `p50` latency** ↓ | **83.93 ms** | 267.14 ms | **86.13 ms** (`+2.20 ms` / `+2.6 %`) |
| **Warm `p95` / `p99` latency** ↓ | 333.46 / 369.14 ms | 493.36 / 582.21 ms | **331.10 / 370.79 ms** |
| **Throughput (`decisions/s`)** ↑ | 8.210 | 3.504 | **7.372** (`2.10x` vs `K=2`) |
| **Peak Metal memory** ↓ | 3.05 GB | — | **3.05 GB** (`3,046.4 MB`, `<= 4.50 GB`) |

### Objective Accuracy & ECE by Family (`1,158` rows)

| Family | Count | `order_averaging=1` Acc. | `order_averaging="auto"` Acc. | `order_averaging="auto"` ECE | `order_averaging="auto"` Brier |
| --- | ---: | ---: | ---: | ---: | ---: |
| `objective` | 364 | 0.9560 | **0.9560** | 0.0263 | 0.0661 |
| `agent_control` | 156 | 0.9872 | **0.9936** | 0.0346 | 0.0155 |
| `verification` | 352 | 0.9631 | **0.9631** | 0.0151 | 0.0538 |
| `robustness` | 286 | 0.8916 | **0.9231** (`+3.15 pp`) | 0.0605 | 0.1547 |

### Objective Accuracy by Candidate Count

| Candidates (`K`) | Count | `order_averaging=1` Acc. | `order_averaging="auto"` Acc. | ECE | Coverage @ margin >= 0.5 | Acc. @ margin >= 0.5 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 690 | 0.9681 | **0.9768** | 0.0255 | 0.9478 | 0.9847 |
| 4 | 312 | 0.8718 | **0.8846** | 0.0769 | 0.9071 | 0.9152 |
| 12 | 156 | 1.0000 | **1.0000** | 0.0123 | 0.9936 | 1.0000 |

### Pass-2 Margin-Gating Breakdown (`order_cutoff = 0.35`)

| Slice | Total rows | Pass-2 triggered (`orders_evaluated = 2`) | Pass-2 share | 1-pass fast-path share |
| --- | ---: | ---: | ---: | ---: |
| All `test` rows | 1,726 | 232 | 13.44 % | **86.56 %** |
| All `choice` rows (`test`) | 1,158 | 232 | 20.03 % | **79.97 %** |
| Objective rows (`test`) | 1,158 | 82 | **7.08 %** | **92.92 %** |
| Objective `choice` rows (`test`) | 806 | 82 | **10.17 %** | **89.83 %** |
| `verification` (`statement`) & `ordinal` (`score`) | 568 | 0 | **0.00 %** | **100.00 %** |
