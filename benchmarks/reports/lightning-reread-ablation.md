# Conditional Prefill Re-Read Ablation — `lightning` (`H2O-Lightning-4B v2.0.6`)

- **Generated:** `2026-12-30T14:04:02.489758+00:00`
- **Checkpoint:** `Ggabc/h2o-lightning-4b-v2.0.6-mlx-4bit` @ `bc1df1f5d81834489f2c6ff1dc6cd2c02412d702`
- **Runtime & host:** `mlx-lm (affine-4bit-group64)` (`two_way=True`, `cygnet-trimmed-v2`, `max_length=8192`), arm64 (macOS-26.6.1-arm64-arm-64bit), isolated single-model process
- **Lever under test:** `reread_below=None` (1-pass baseline) vs `reread_below=0.90, reread_max_tokens=2000` (trained doubled user turn `"\n\nRead the same input again before answering:\n"`, arithmetic probability averaging `p_avg = 0.5 * (p_1 + p_2)`, `0` generated tokens)

## 1. JevBench 231 Public Suite (`POST /v1/systemone`, `--calibration none`)

Harness commit: `609a664e81f46e03731600bd7bd9f1b7a61257c5`.

| Tier | Mode | Correct | Accuracy ↑ | Chance-corr. ↑ | Brier ↓ | ECE ↓ | Pass-2 share | HTTP p50 | HTTP p50 Δ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `original` (`72`) | `reread_below=None` | 71 / 72 | 98.61 % | 97.98 % | 0.0528 | 0.0977 | 0 / 72 (0.0 %) | 88.8 ms | — |
| `original` (`72`) | `reread_below=0.90` | 71 / 72 | 98.61 % | 97.98 % | 0.0474 | 0.0924 | 32 / 72 (44.4 %) | 121.0 ms | +36.2 % |
| `easy` (`48`) | `reread_below=None` | 48 / 48 | 100.00 % | 100.00 % | 0.0123 | 0.0858 | 0 / 48 (0.0 %) | 87.3 ms | — |
| `easy` (`48`) | `reread_below=0.90` | 48 / 48 | 100.00 % | 100.00 % | 0.0125 | 0.0865 | 15 / 48 (31.2 %) | 112.9 ms | +29.3 % |
| `hard` (`111`) | `reread_below=None` | 89 / 111 | 80.18 % | 70.14 % | 0.2987 | 0.0930 | 0 / 111 (0.0 %) | 456.9 ms | — |
| `hard` (`111`) | `reread_below=0.90` | 87 / 111 | 78.38 % | 67.43 % | 0.2932 | 0.0798 | 63 / 111 (56.8 %) | 1370.2 ms | +199.9 % |
| **all (`231`)** | `reread_below=None` | 208 / 231 | 90.04 % | 85.41 % | 0.1626 | 0.0930 | 0 / 231 (0.0 %) | 116.4 ms | — |
| **all (`231`)** | `reread_below=0.90` | 206 / 231 | 89.18 % | 84.14 % | 0.1583 | 0.0851 | 110 / 231 (47.6 %) | 268.9 ms | +131.0 % |

- **Token accounting (`/v1/systemone`):** `input_tokens = 137,392`, `processed_input_tokens = 211,888` (`+74,496` second-pass prefill tokens across `110` re-read items; `output_tokens = 0`).
- **Item-level transitions (`231` items):** `0` fixed (`[]`), `2` regressed (`['hard-opus-b-ambiguous-09', 'hard-opus-c-temporal_numeric-08']`), net `-2`.

## 2. OpenDecision `core.jsonl` (`test` split: `1,726` decisions / `1,158` objective rows)

| Slice | Mode | Accuracy ↑ | Brier ↓ | NLL ↓ | ECE ↓ | Pass-2 share | Warm p50 | Warm p50 Δ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Objective (`1,158`, calibrated)** | `reread_below=None` | 0.9465 | 0.0810 | 0.1579 | 0.0158 | 0 / 1158 (0.0 %) | 95.77 ms | — |
| **Objective (`1,158`, calibrated)** | `reread_below=0.90` | 0.9387 | 0.0933 | 0.1769 | 0.0185 | 824 / 1158 (71.2 %) | 248.82 ms | +159.81 % |
| Objective (`1,158`, uncalibrated) | `reread_below=None` | 0.9465 | 0.1027 | 0.2362 | 0.1067 | 0.0 % | 95.77 ms | — |
| Objective (`1,158`, uncalibrated) | `reread_below=0.90` | 0.9387 | 0.1088 | 0.2442 | 0.1029 | 71.2 % | 248.82 ms | +159.81 % |
| `objective` (`364`) | `None` -> `0.90` | 0.9560 -> 0.9533 | 0.0588 -> 0.0646 | 0.0960 -> 0.1088 | 0.0261 -> 0.0204 | 199 / 364 (54.7 %) | — | — |
| `agent_control` (`156`) | `None` -> `0.90` | 0.9872 -> 0.9808 | 0.0244 -> 0.0318 | 0.0640 -> 0.0766 | 0.0412 -> 0.0326 | 112 / 156 (71.8 %) | — | — |
| `verification` (`352`) | `None` -> `0.90` | 0.9631 -> 0.9688 | 0.0538 -> 0.0537 | 0.0883 -> 0.0894 | 0.0151 -> 0.0128 | 351 / 352 (99.7 %) | — | — |
| `robustness` (`286`) | `None` -> `0.90` | 0.8916 -> 0.8601 | 0.1735 -> 0.2122 | 0.3736 -> 0.4261 | 0.0576 -> 0.0613 | 162 / 286 (56.6 %) | — | — |
| `policy` (`44` labeled in `subjective`) | `None` -> `0.90` | 0.9773 -> 1.0000 | — | — | — | 194 / 204 (95.1 %) | — | — |

- **Held-out `validation` split (`496` objective rows, calibrated `lightning.json`):** accuracy `0.9677` -> `0.9738`, Brier `0.0542` -> `0.0469`, NLL `0.1041` -> `0.0907`, ECE `0.0049` -> `0.0125`.
- **Warm `p50` latency gate (`<= +15.0 %`):** `95.77 ms` -> `248.82 ms` (`+159.81 %`, gate_passed=`False`).
- **Peak Metal memory:** `3.05 GB` (`None`) vs `3.13 GB` (`0.90`), within `<= 4.50 GB` budget.

## 3. Threshold Sweep (`tau <= 0.90` on JevBench 231) & Default Policy Decision

Because `H2O-Lightning-4B v2.0.6` was distilled against soft teacher targets whose uncalibrated (`T = 1.0`) top-1 probabilities cluster around `0.88–0.92` even on 100%-accurate `easy` items (`easy` `p25 = 0.8935`, `p50 = 0.9139`) and `0.85–0.895` on binary `noul`/verification statements (`99.7 %` of `core.jsonl` `verification` and `91.7 %` of `original` `noul` sit below `0.90`), `reread_below=0.90` triggers Pass 2 on `47.6 %` of JevBench 231 and `71.2 %` of `core.jsonl` objective rows:

| `reread_below` (`tau`) | JevBench All (`231`) | JevBench `hard` (`111`) | Brier ↓ | ECE ↓ | Pass-2 share | HTTP p50 | HTTP p50 Δ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `None` (`0.00`) | **208 / 231 (90.04 %)** | **89 / 111 (80.18 %)** | 0.1626 | 0.0930 | 0 / 231 (0.0 %) | **116.4 ms** | — |
| `0.60` | 206 / 231 (89.18 %) | 87 / 111 (78.38 %) | 0.1619 | 0.0856 | 17 / 231 (7.4 %) | 117.8 ms | +1.2 % |
| `0.70` | 206 / 231 (89.18 %) | 87 / 111 (78.38 %) | 0.1615 | 0.0847 | 24 / 231 (10.4 %) | 127.1 ms | +9.2 % |
| `0.80` | 206 / 231 (89.18 %) | 87 / 111 (78.38 %) | 0.1581 | 0.0853 | 34 / 231 (14.7 %) | 158.1 ms | +35.9 % |
| `0.90` | 206 / 231 (89.18 %) | 87 / 111 (78.38 %) | **0.1583** | **0.0851** | 110 / 231 (47.6 %) | 268.9 ms | +131.0 % |

**Engineering conclusion (`reread_below=None` retained as catalog default; opt-in via `reread_below` / `--reread-below`):**

1. **Two-way attention already subsumes Pass-1 bidirectional cross-reading:** On `<= 4,096`-token prompts, `lightning`'s default two-way full attention (`two_way=True`) already lets state, question, and option tokens attend bidirectionally in Pass 1 (`+7` items over causal one-way). Doubling the user turn in Pass 2 improves probability calibration on JevBench (`Brier 0.1626 -> 0.1583`, `ECE 0.0930 -> 0.0851`) and lifts `core.jsonl` `policy` (`0.9773 -> 1.0000`), `verification` (`0.9631 -> 0.9688`), and held-out `validation` (`0.9677 -> 0.9738`), but does not lift JevBench top-1 accuracy (`208 -> 206`) and repeats adversarial `state_injection` payloads twice on `core.jsonl` `robustness` (`0.8916 -> 0.8601`).
2. **Latency & single-pass prefill gate:** At `reread_below=0.90`, `core.jsonl` `test` warm `p50` rises by `+159.81 %` (`95.77 ms -> 248.82 ms`, exceeding the `<= +15 %` default gate). Keeping `reread_below=None` by default on `MODEL_SPECS["lightning"]` (matching H2O's own `serve_config.json` / `two-way` default profile) preserves `0.0 ms` single-pass latency and single-pass `ask()` / `guards.screen()` prefill invariants, while exposing opt-in conditional prefill re-reading (`DecisionModel(..., reread_below=0.70)` or `--reread-below 0.90 --reread-max-tokens 2000`) for causal one-way deployments and calibration-sensitive `choice` / `noul` workloads.
