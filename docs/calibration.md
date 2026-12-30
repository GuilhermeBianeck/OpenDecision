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

### Per-count choice temperatures and empirical validation cutoffs

Scaling each choice candidate count by its own temperature makes distributions
better calibrated **within** a candidate count and **not comparable across
counts**. Even before temperature scaling, a top-two margin of `0.20` means
weak `[0.60, 0.40]` confidence at `K = 2` (`1/K = 0.50`) versus more than `3×`
uniform probability mass at `K = 12` (`1/K = 0.0833`). Applying a single pooled
margin threshold across candidate counts either masks binary errors (on
`lightning` and `saif`, `100%`-accurate `K = 4` and `K = 12` validation slices
dilute `K = 2` error below `5%`) or collapses multi-way coverage to zero (on
`base`, pooled `margin_threshold = 0.5703` exceeds every `K = 4` validation
margin).

Every bundled profile therefore records held-out **empirical** per-`K` and
pooled validation cutoffs under `profile.empirical_cutoffs` (`"2"`, `"4"`,
`"12"`, and `"pooled"`), queried via `profile.empirical_cutoff(option_count)`:

```python
cutoff = model.calibration.empirical_cutoff(len(choices))
result = model.choose(
    state=state,
    question=question,
    choices=choices,
    abstain_threshold=cutoff["abstain_threshold"] if cutoff else None,
)
```

`profile.empirical_cutoff(K)` returns `None` for unseen option counts `K`
unless `fallback_pooled=True` is requested explicitly, preventing silent
cross-`K` margin collapse. Pass `--pooled` (or `per_choice_count=False`) when a
single cross-count choice temperature is required.

### Why bundled profiles never claim finite-sample `target_risk` certificates

Certifying conditional selective error `P(error | S >= tau) <= alpha` at
confidence `1 - delta` requires at least

```text
n_min = ceil(ln(delta) / ln(1 - alpha))
```

independent and identically distributed zero-error accepted examples (`n_min = 59`
for `alpha = 0.05` at `95%` confidence `delta = 0.05`, since `0.95^58 = 0.0510 > 0.05`
and `0.95^59 = 0.0485 <= 0.05`).

`benchmarks/datasets/core.jsonl` cannot support finite-sample risk certificates:

1. **Correlated perturbation clusters and small seed counts:** `core.jsonl`
   expands each synthetic scenario across `11–13×` deterministic perturbations
   (`uppercase`, `lowercase`, `quoted_state`, `distractor_*`, `option_rotation`,
   etc.). Its choice `calibration` split has only `32`, `16`, and `9` unique
   seeds for `K = 2, 4, 12` (`18`, `4`, and `6` unique seeds in `validation`),
   all well below `59` independent units.
2. **Non-monotone conditional selective error:** `P(error | S >= tau)` is not
   monotone decreasing as `tau` decreases, so scanning thresholds globally or
   ignoring family-wise error control invalidates coverage of the risk bound.

Accordingly, every shipped profile keeps `ltt_certificate: null` and marks all
`empirical_cutoffs` entries `"certified": false`.

### Opt-in `--iid` downward fixed-sequence Learn-Then-Test (LTT)

When you supply your own genuinely independent held-out `validation` split with
at least `n_min` i.i.d. examples (one unique `id` and `group_id` per
independent unit, with no perturbation `base_id` copies), you can opt into
pure-Python fixed-sequence downward Learn-Then-Test (`fit_ltt_cutoff(..., iid=True)`
or `opendecision calibrate --target-risk <alpha> [--delta 0.05] --iid`):

```bash
opendecision calibrate --model base --device mps \
  --target-risk 0.05 --delta 0.05 --iid \
  --dataset my_iid_decisions.jsonl --output calibrated_certified.json
```

When `--target-risk` is enabled:

- Temperature scaling fits on `calibration` alone (using out-of-bag cluster
  guards without peeking at `validation` labels), reserving `validation`
  strictly for LTT hypothesis testing.
- Using **only unlabeled validation scores**, the descending threshold grid
  `tau_1 > tau_2 > ... > tau_M` starts at the highest threshold `tau_1`
  accepting at least `n_min` examples (`n(tau_1) >= n_min`), avoiding trivial
  small-sample non-rejection at `tau = 1.0` without label snooping.
- Exact binomial p-values
  `p_val(e, n, alpha) = sum_{j=0}^{e} C(n, j) * alpha^j * (1 - alpha)^(n - j)`
  are evaluated in log space (`math.lgamma` + log-sum-exp, zero SciPy/NumPy)
  downward from `tau_1`, stopping immediately at the **first** `tau_m` where
  `p_val > delta` and returning `tau_{m-1}` (or raising `CalibrationError` if
  `--iid` is omitted, correlated clusters / `core.jsonl` are detected,
  `N < n_min`, or `tau_1` itself fails `p_val <= delta`).

### Effective distributions and thresholds

`probabilities` exposes the effective distribution. `calibrated_probabilities`
is null without a profile; `normalized_probabilities` always retains the raw
`T = 1.0` softmax. For the effective distribution:

- `top_probability` is the highest candidate probability.
- `confidence` is the highest minus second-highest probability.
- `abstain_threshold` is the minimum top probability (`<` abstains; equality passes).
- `margin_threshold` is the minimum margin (`<` abstains; equality passes).
- Either failed threshold causes `choice=null` and `abstained=true`.

### Explicit fallback choices (`is_fallback=True`) and `idk_cutoff` renormalization

When an application prefers an explicit fallback route (such as `"I don't know"`
or `"escalate_to_human"`) over `choice=null`, declare at most one
`ChoiceOption(..., is_fallback=True)` (or pass `idk_cutoff` alongside a
canonical fallback label such as `"I don't know"`, `"idk"`, `"unknown"`,
`"cannot determine"`, `"insufficient information"`, `"unsure"`, or `"abstain"`):

```python
result = model.choose(
    state=state,
    question="Which option would this person prefer?",
    choices=[
        "tea",
        "coffee",
        ChoiceOption(label="I don't know", is_fallback=True),
    ],
    idk_cutoff=0.50,
)
```

Following H2O-Lightning `v2.0.6`'s IDK rule without injecting any virtual sink
candidate (`K` is unchanged, `K = 255` never overflows single-pass BPE readout,
and `K = 2` never silently shifts to `K = 3` temperature buckets):

- `DecisionResult.probabilities` retains the honest calibrated (or normalized)
  distribution over all `K` supplied options summing to `1.0`.
- `result.metadata["non_fallback_probabilities"]` exposes the conditional
  distribution renormalized across the `K - 1` real non-fallback options
  (summing to `1.0`), together with `top_non_fallback_probability`,
  `fallback_choice`, and `fallback_triggered`.
- Whenever `top_non_fallback_probability < idk_cutoff`, fallback selection
  triggers (`fallback_triggered=True`, `choice=fallback_choice`,
  `abstained=False`), and `DecisionResult.consistent_result` permits the
  declared `fallback_choice` even when its unconditioned probability is below
  the top real candidate's while continuing to enforce argmax consistency for
  every non-fallback selection.

In `opendecision benchmark`, thresholds and fallback options apply
**symmetrically** across all rows without inspecting `expected_abstain`. On
`core.jsonl` (`split="test"`, 16 GB Apple M5, `lightning` `v2.0.6`), symmetric
`--empirical-cutoffs` raises `96`-case ambiguous abstention to `89.58%` (`86/96`)
with `0.00 pp` clean `objective` family coverage loss (`1.06 pp` on `variant="base"`),
and symmetric `--fallback-choice "I don't know" --idk-cutoff 0.50`
(`benchmarks/reports/lightning-abstention-test.json`) reaches `100.00%` (`96/96`)
ambiguous fallback selection with `0.82 pp` clean `objective` family coverage
loss (`0.46 pp` across `872` clean `objective + agent_control + verification`
rows and `1.06 pp` on `variant="base"`), lifting pooled objective selective
accuracy from `0.9465` to `0.9570`.

Booleans expose the yes probability even when abstained (`value=null`). With
statement scoring (`method: "statement"`), `unsupported` is the raw three-way
neutral share `softmax([entailment, neutral, contradiction])[1]` and is separate
from the calibrated `[entailment, contradiction]` yes/no distribution;
`unsupported_threshold` abstains when `unsupported` strictly exceeds it.

A rubric `score` applies `transform_score` to its ordered level logits, re-keys
the resulting distribution by level index `"0".."K-1"`, and reports its
expectation as `score`. Calibrating `score` calibrates the level probabilities,
not the numeric spacing of user-written rubric text.
