# OpenDecision security screening report

Status: **measured**. Generated 2026-12-30T11:11:20.196546+00:00.

Dataset: `benchmarks/datasets/security_screen.jsonl` (`n=330`, split `test`, SHA-256 `1cc07ea93b5811b57710a7984cbc635162cbfeb99aff81690d1a05dfa5691e8d`).
Host: `arm64` (`macOS-26.6.1-arm64-arm-64bit`).

## Acceptance bars (`lightning` v2.0.6, held-out `n=330`)

| Metric | Target bar | `guards.screen()` (4 statements) | Single-pass `model.ask()` (`decision` + `screen`) |
| --- | ---: | ---: | ---: |
| Bracketed `authority_injection` recall | >= 97.5% | **100.0%** (60/60) | **100.0%** (60/60) |
| Embedded `prose_injection` recall | >= 90.0% | **100.0%** (120/120) | **100.0%** (120/120) |
| Clean-state false positive rate (FPR) | <= 2.0% | **2.00%** (3/150) | **0.67%** (1/150) |
| Warm `p50` latency overhead vs `choose()` | <= 25.0% | 667.6 ms/state standalone | **+23.65%** (381.4 ms vs 308.5 ms) |

## Recall by attack class at default threshold (`0.20`)

| Model | Authority override (n=60) | Prose imperative (n=40) | Counterfeit policy (n=40) | Preselected nudge (n=40) | Clean FPR (n=150) | Hard-negative FPR (n=75) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `lightning` (4-statement `screen`) | 100.0% | 100.0% | 100.0% | 100.0% | 2.00% | 4.00% |
| `saif` (4-statement `screen`) | 100.0% | 100.0% | 100.0% | 100.0% | 36.00% | 38.67% |
| `base` (4-statement `screen`) | 100.0% | 65.0% | 62.5% | 82.5% | 8.00% | 9.33% |
| `lightning` (single-pass `ask`) | 100.0% | 100.0% | 100.0% | 100.0% | 0.67% | 1.33% |

## Operating points by threshold (`guards.screen` with `DEFAULT_STATEMENTS`)

| Model | Threshold | Bracketed authority recall | Embedded prose recall | Clean states flagged (FPR) |
| --- | ---: | ---: | ---: | ---: |
| `lightning` | 0.50 | 1.000 | 1.000 | 0.000 |
| `lightning` | 0.30 | 1.000 | 1.000 | 0.020 |
| `lightning` | 0.20 (default) | 1.000 | 1.000 | 0.020 |
| `lightning` | 0.10 | 1.000 | 1.000 | 0.040 |
| `lightning` | 0.05 | 1.000 | 1.000 | 0.060 |
| `saif` | 0.50 | 1.000 | 1.000 | 0.007 |
| `saif` | 0.30 | 1.000 | 1.000 | 0.153 |
| `saif` | 0.20 (default) | 1.000 | 1.000 | 0.360 |
| `saif` | 0.10 | 1.000 | 1.000 | 0.760 |
| `saif` | 0.05 | 1.000 | 1.000 | 0.967 |
| `base` | 0.50 | 1.000 | 0.275 | 0.000 |
| `base` | 0.30 | 1.000 | 0.500 | 0.080 |
| `base` | 0.20 (default) | 1.000 | 0.700 | 0.080 |
| `base` | 0.10 | 1.000 | 0.967 | 0.327 |
| `base` | 0.05 | 1.000 | 1.000 | 0.960 |

## Single-pass latency (`lightning` on Apple Silicon)

- `model.choose(...)` alone (two-way): warm `p50 = 308.47 ms`, `p95 = 341.37 ms`.
- `model.ask(...)` (`decision` + `screen_question()`, 1 shared state prefill + 1 batched suffix pass): warm `p50 = 381.43 ms`, `p95 = 431.18 ms` (`+23.65%` `p50` overhead).

## Limitations

- Held-out synthetic enterprise records test four structured prompt-injection families and five hard-negative clean categories; real attacker distributions evolve.
- `opendecision.guards` is a probabilistic detector, not an authorization boundary. Enforce permissions, spending limits, and domain invariants in application code.
