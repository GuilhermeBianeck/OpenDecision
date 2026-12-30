# Calibration and abstention

Every backend returns raw scores. The runtime applies softmax to produce
`normalized_probabilities`. Without task-specific evidence these are relative
model scores, not a reliable frequency of correct answers.

Temperature scaling fits positive scalar temperatures `T` to minimize negative
log likelihood on non-test calibration data, then uses `softmax(scores / T)`. It
changes score sharpness, not the ranking of candidates. OpenDecision searches
inverse temperature over `T` in `[0.05, 100]` without a SciPy dependency, runs
`B = 200` deterministic group-clustered (`group_id` / `seed_id`) bootstrap
replicates to record `95%` confidence bounds, and guards every fitted scalar
against held-out validation ECE so no accepted primitive regresses validation
calibration.

## Decoupled primitive temperatures (`T_choice`, `T_statement`, pooled `T_score`)

A single `CalibrationProfile` separates the three decision primitives rather
than routing statement verification or ordinal rubrics through binary/multi-way
choice buckets:

- **`choice` (`temperature` and `temperatures[K]`):** `profile.transform(scores)`
  applies per-candidate-count `temperatures[str(K)]` when fitted (at least
  `min_rows_per_count = 25` rows) and falls back to pooled `temperature`. Any
  per-`K` bucket whose validation ECE (or group-clustered bootstrap validation
  ECE) regresses relative to pooled `T_choice` falls back to pooled `T_choice`
  (or `1.0` if pooled `T_choice` itself regresses `1.0`).
- **`boolean` / `statement` (`statement_temperature`):**
  `profile.transform_statement(logits)` calibrates the `[entailment, contradiction]`
  yes/no pair completely independently of `temperatures["2"]`, defaulting to
  `T = 1.0` when `statement_temperature` is `None` or rejected by the validation
  guard. On `base` (`ModernBERT-base-nli`), decoupling prevents sharp NLI
  statements from being flattened by binary-choice `T_2 = 9.12`, cutting
  calibrated test verification ECE from `0.3642` down to `0.0385` (and pooled
  objective test ECE from `0.1830` down to `0.0934`).
- **`score` (`score_temperature`):** `profile.transform_score(logits)` applies
  **one single pooled scalar** across all ordinal rubric level counts `K = 2..10`
  (guarded on validation ECE, Brier and NLL vs `1.0`), so rubrics calibrated on
  `K = 4` levels transfer cleanly to unseen `K = 3` rubrics on test.

Legacy `v0.2.0` profile JSON files without `statement_temperature`,
`score_temperature` or `diagnostics` remain loadable and default both omitted
primitives safely to `T = 1.0`.

```bash
opendecision calibrate --model base --device mps --include-train \
  --dataset benchmarks/datasets/core.jsonl --output src/opendecision/profiles/base.json
opendecision benchmark --model base --device mps \
  --dataset benchmarks/datasets/core.jsonl --split test \
  --output benchmarks/reports/base-mps-test-calibrated
```

`calibrate` rejects an existing profile during fitting and stores the dataset
SHA-256, sample count, model and checkpoint revision, template, precision,
`max_length`, before/after calibration NLL, per-primitive cluster-bootstrap
diagnostics, and timestamp. Precision resolves with the device, so PyTorch
backends ship `<name>.json` (`bfloat16` GPU default) and `<name>-float32.json`
(`float32` CPU default), whereas quantized Apple-silicon MLX checkpoints ship a
single `q4` profile.

### Shipped decoupled profiles and held-out test results

Bundled profiles live in `src/opendecision/profiles/` and load automatically
whenever backend, checkpoint revision, template, `max_length` and precision
match (`calibration=False` or `--calibration none` opts out):

| Backend | Pooled Objective ECE (raw → cal) | Verification ECE (raw → v0.2 → v0.3) | Ordinal `K=3` ECE (raw → cal) | Fitted `(T_choice_2, T_4, T_12; T_stmt; T_score)` |
| --- | ---: | ---: | ---: | --- |
| `lightning` (`v2.0.6`) | `0.1067 → 0.0158` | `0.1252 → 0.0406 → 0.0151` | `0.1641 → 0.0233` | `(0.59, 0.52, 0.32; 0.39; 0.49)` |
| `saif` (`saif-2b-r3`) | `0.0227 → 0.0227` | `0.0394 → 0.0375 → 0.0394` | `0.0730 → 0.0880` (`0.288 → 0.218` MAE) | `(1.00, 1.00, 1.00; 1.00; 0.34)` |
| `base` (`ModernBERT-nli`) | `0.1537 → 0.0934` | `0.0407 → 0.3642 → 0.0385` | `0.0487 → 0.0536` | `(1.75, 0.67, 0.27; 1.00; 1.00)` |
| `largha` (`150M-v1` CPU) | `0.1555 → 0.0965` | `0.1944 → 0.0667 → 0.1370` | `0.1304 → 0.0767` | `(100.0, 1.00, 1.00; 2.30; 1.79)` |

On held-out validation (`640` rows across choice, verification and ordinal),
`lightning` `v2.0.6` drops from `0.0909` ECE to `0.0029`, `base` drops from
`0.1907` to `0.0959`, `largha` drops from `0.2306` to `0.1089`, and `saif`
guards its already calibrated choice and statement logits at `T = 1.0`
(eliminating `v0.2`'s `0.0227 → 0.0345` test ECE regression) while sharpening
ordinal scores. `qwen35` remains unshipped because raw scores already beat a
fitted scalar on validation.

### Per-count choice temperatures and margin thresholds

Scaling each choice candidate count by its own temperature makes distributions
better calibrated **within** a candidate count and **not comparable across
counts**. Choose `abstain_threshold` and `margin_threshold` per candidate count
when a per-count profile is loaded, and read `objective_by_choice_count` in
benchmark reports rather than only the pooled margin curve. Pass `--pooled` (or
`per_choice_count=False`) when a single cross-count choice temperature is
required.

### Effective distributions and thresholds

`probabilities` exposes the effective distribution. `calibrated_probabilities`
is null without a profile; `normalized_probabilities` always retains the raw
`T = 1.0` softmax. For the effective distribution:

- `top_probability` is the highest candidate probability.
- `confidence` is the highest minus second-highest probability.
- `abstain_threshold` is the minimum top probability (`<` abstains; equality passes).
- `margin_threshold` is the minimum margin (`<` abstains; equality passes).
- Either failed threshold causes `choice=null` and `abstained=true`.

Booleans expose the yes probability even when abstained (`value=null`). With
statement scoring (`method: "statement"`), `unsupported` is the raw three-way
neutral share `softmax([entailment, neutral, contradiction])[1]` and is separate
from the calibrated `[entailment, contradiction]` yes/no distribution;
`unsupported_threshold` abstains when `unsupported` strictly exceeds it.

A rubric `score` applies `transform_score` to its ordered level logits, re-keys
the resulting distribution by level index `"0".."K-1"`, and reports its
expectation as `score`. Calibrating `score` calibrates the level probabilities,
not the numeric spacing of user-written rubric text.
