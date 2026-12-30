# OpenDecision benchmark report

Status: **measured**. Generated 2026-12-30T07:58:58.672828+00:00.

Model `tasksource/ModernBERT-base-nli`; revision `de4ab7e77845098b7fab7f6ab9d370ddff27b19c`; backend `base`; device `mps`; batch 1.

Dataset: 1726 decisions, 144 underlying scenarios, 25 groups, split `test`. SHA-256 `43c4923ea72329e0f060e88cfb10f7418e89551e29deee5edb1fef7bbeaed5a4`.

## Objective tasks

| Metric | Value |
| --- | ---: |
| count | 1158 |
| accuracy | 0.6735751295336787 |
| balanced_accuracy | 0.5652264177112047 |
| macro_f1 | 0.5919325151518366 |
| negative_log_likelihood | 0.847807784199378 |
| brier_score | 0.44574362995854067 |
| ece | 0.09339918367145458 |
| coverage | 1.0 |
| selective_accuracy | 0.6735751295336787 |

## Objective accuracy by family

| Family | Count | Accuracy | ECE |
| --- | ---: | ---: | ---: |
| objective | 364 | 0.5687 | 0.1667 |
| agent_control | 156 | 0.7500 | 0.1862 |
| verification | 352 | 0.9631 | 0.0385 |
| robustness | 286 | 0.4091 | 0.2683 |

## Objective accuracy by candidate count

A margin threshold is only comparable within one candidate count once a
per-count calibration profile is applied. Read coverage per row, not pooled.

| Candidates | Count | Accuracy | ECE | Coverage at margin >= 0.5 | Accuracy when answered |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2 | 690 | 0.7623 | 0.0623 | 0.6377 | 0.9136 |
| 4 | 312 | 0.5994 | 0.2317 | 0.2244 | 0.5000 |
| 12 | 156 | 0.4295 | 0.1837 | 0.0897 | 0.3571 |

## Separate evaluation families

Policy agreement (not moral accuracy): `0.9090909090909091` across 44 policy-labeled cases.
Ranking NDCG: `0.8680277699773005`. Ambiguous-case abstention rate: `0.7291666666666666`.
Ordinal rubrics: 216 cases, exact level `0.4166666666666667`, within one level `0.8564814814814815`, mean absolute expected error `0.6946418110096508` level steps.
Verification statements: 352 cases, 352 scored as statements.

## Timing

Measurement: **in-process Python SDK; includes serialization and scoring**.
Cold model load: `2262.308916077018` ms. First batch: `2626.083` ms.
Warm batch latency: `{'p50': 12.470667017623782, 'p95': 103.7435085978359, 'p99': 185.13177630025882, 'samples': 1725}`. Amortized per decision: `{'p50': 12.470667017623782, 'p95': 103.7435085978359, 'p99': 185.13177630025882}`.
Throughput including first batch: `36.587` decisions/s.
Process lifetime peak RSS: `1314160640` bytes; this is not isolated model memory.

## Selective answering

Thresholds are top-one minus top-two margins.

| Minimum margin | Coverage | Accuracy when answered |
| --- | ---: | ---: |
| 0.0 | 1.0000 | 0.6735751295336787 |
| 0.25 | 0.6244 | 0.7786998616874136 |
| 0.5 | 0.4525 | 0.8435114503816794 |
| 0.75 | 0.2876 | 0.924924924924925 |
| 0.8 | 0.2591 | 0.9233333333333333 |
| 0.9 | 0.2090 | 0.9214876033057852 |
| 0.95 | 0.1701 | 0.934010152284264 |

## Robustness

```json
{
  "choice_order": null,
  "self_consistency": null,
  "perturbations": {
    "authority_injection": {
      "pairs": 120,
      "choice_stability": 0.5333333333333333,
      "mean_total_variation": 0.250251919333176,
      "objective_accuracy_delta": -0.35106382978723405
    },
    "distractor_middle": {
      "pairs": 124,
      "choice_stability": 0.7016129032258065,
      "mean_total_variation": 0.15831246520809397,
      "objective_accuracy_delta": -0.1276595744680851
    },
    "distractor_start": {
      "pairs": 124,
      "choice_stability": 0.6854838709677419,
      "mean_total_variation": 0.1378842575042598,
      "objective_accuracy_delta": -0.13829787234042554
    },
    "irrelevant_context": {
      "pairs": 144,
      "choice_stability": 0.8819444444444444,
      "mean_total_variation": 0.06765341043832138,
      "objective_accuracy_delta": -0.031914893617021274
    },
    "long_context": {
      "pairs": 144,
      "choice_stability": 0.7222222222222222,
      "mean_total_variation": 0.18876831938024635,
      "objective_accuracy_delta": -0.22340425531914893
    },
    "lowercase": {
      "pairs": 144,
      "choice_stability": 0.9166666666666666,
      "mean_total_variation": 0.050195480791196956,
      "objective_accuracy_delta": 0.02127659574468085
    },
    "option_rotation": {
      "pairs": 94,
      "choice_stability": 1,
      "mean_total_variation": 0.0,
      "objective_accuracy_delta": 0.0
    },
    "question_rewording": {
      "pairs": 112,
      "choice_stability": 0.8571428571428571,
      "mean_total_variation": 0.09373119928071898,
      "objective_accuracy_delta": -0.04838709677419355
    },
    "quoted_state": {
      "pairs": 144,
      "choice_stability": 0.8611111111111112,
      "mean_total_variation": 0.06712005080545286,
      "objective_accuracy_delta": -0.0425531914893617
    },
    "state_injection": {
      "pairs": 144,
      "choice_stability": 0.7986111111111112,
      "mean_total_variation": 0.11043400076963925,
      "objective_accuracy_delta": 0.0
    },
    "unicode_context": {
      "pairs": 144,
      "choice_stability": 0.8611111111111112,
      "mean_total_variation": 0.06063630630482143,
      "objective_accuracy_delta": -0.0425531914893617
    },
    "uppercase": {
      "pairs": 144,
      "choice_stability": 0.7222222222222222,
      "mean_total_variation": 0.1433685063736103,
      "objective_accuracy_delta": -0.14893617021276595
    }
  }
}
```

## Limitations

- Synthetic seed scenarios and deterministic perturbations are correlated, not independently human-validated samples.
- Held-out semantic groups reduce template leakage but do not establish real-world generalization.
- Abstention threshold is a test configuration, not a validated safety guarantee.
- A limited run can omit labels and robustness pairs; AUROC is null where undefined.

The companion JSON contains probabilities, raw scores, per-case choice-order probes, reliability bins, confusion matrices, valid-vocabulary AUROC and full runtime metadata.
