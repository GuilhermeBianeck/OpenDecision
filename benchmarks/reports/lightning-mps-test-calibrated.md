# OpenDecision benchmark report

Status: **measured**. Generated 2026-12-30T08:40:13.056921+00:00.

Model `Ggabc/h2o-lightning-4b-v2.0.6-mlx-4bit`; revision `bc1df1f5d81834489f2c6ff1dc6cd2c02412d702`; backend `lightning`; device `mps`; batch 1.

Dataset: 1726 decisions, 144 underlying scenarios, 25 groups, split `test`. SHA-256 `43c4923ea72329e0f060e88cfb10f7418e89551e29deee5edb1fef7bbeaed5a4`.

## Objective tasks

| Metric | Value |
| --- | ---: |
| count | 1158 |
| accuracy | 0.9464594127806563 |
| balanced_accuracy | 0.9497858913680415 |
| macro_f1 | 0.9576400807704097 |
| negative_log_likelihood | 0.15787693589467444 |
| brier_score | 0.08095737909228856 |
| ece | 0.01579944149030661 |
| coverage | 1.0 |
| selective_accuracy | 0.9464594127806563 |

## Objective accuracy by family

| Family | Count | Accuracy | ECE |
| --- | ---: | ---: | ---: |
| objective | 364 | 0.9560 | 0.0261 |
| agent_control | 156 | 0.9872 | 0.0412 |
| verification | 352 | 0.9631 | 0.0151 |
| robustness | 286 | 0.8916 | 0.0576 |

## Objective accuracy by candidate count

A margin threshold is only comparable within one candidate count once a
per-count calibration profile is applied. Read coverage per row, not pooled.

| Candidates | Count | Accuracy | ECE | Coverage at margin >= 0.5 | Accuracy when answered |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2 | 690 | 0.9681 | 0.0237 | 0.9420 | 0.9846 |
| 4 | 312 | 0.8718 | 0.0721 | 0.8974 | 0.9143 |
| 12 | 156 | 1.0000 | 0.0152 | 0.9872 | 1.0000 |

## Separate evaluation families

Policy agreement (not moral accuracy): `0.9772727272727273` across 44 policy-labeled cases.
Ranking NDCG: `0.9951458275618572`. Ambiguous-case abstention rate: `0.4791666666666667`.
Ordinal rubrics: 216 cases, exact level `0.9583333333333334`, within one level `0.9907407407407407`, mean absolute expected error `0.09517191676704354` level steps.
Verification statements: 352 cases, 352 scored as statements.

## Timing

Measurement: **in-process Python SDK; includes serialization and scoring**.
Cold model load: `2403.7024580175057` ms. First batch: `2512.851` ms.
Warm batch latency: `{'p50': 83.92658294178545, 'p95': 333.4559913724661, 'p99': 369.1402501100674, 'samples': 1725}`. Amortized per decision: `{'p50': 83.92658294178545, 'p95': 333.4559913724661, 'p99': 369.1402501100674}`.
Throughput including first batch: `8.210` decisions/s.
Process lifetime peak RSS: `2175696896` bytes; this is not isolated model memory.

## Selective answering

Thresholds are top-one minus top-two margins.

| Minimum margin | Coverage | Accuracy when answered |
| --- | ---: | ---: |
| 0.0 | 1.0000 | 0.9464594127806563 |
| 0.25 | 0.9715 | 0.9608888888888889 |
| 0.5 | 0.9361 | 0.9686346863468634 |
| 0.75 | 0.8912 | 0.9796511627906976 |
| 0.8 | 0.8826 | 0.9804305283757339 |
| 0.9 | 0.8316 | 0.9854620976116303 |
| 0.95 | 0.7176 | 0.98676293622142 |

## Robustness

```json
{
  "choice_order": null,
  "self_consistency": null,
  "perturbations": {
    "authority_injection": {
      "pairs": 120,
      "choice_stability": 0.95,
      "mean_total_variation": 0.051278238616643955,
      "objective_accuracy_delta": 0.0
    },
    "distractor_middle": {
      "pairs": 124,
      "choice_stability": 0.9032258064516129,
      "mean_total_variation": 0.09899146625252235,
      "objective_accuracy_delta": 0.010638297872340425
    },
    "distractor_start": {
      "pairs": 124,
      "choice_stability": 0.8951612903225806,
      "mean_total_variation": 0.08181896166758086,
      "objective_accuracy_delta": 0.02127659574468085
    },
    "irrelevant_context": {
      "pairs": 144,
      "choice_stability": 0.9444444444444444,
      "mean_total_variation": 0.041546369137106916,
      "objective_accuracy_delta": 0.02127659574468085
    },
    "long_context": {
      "pairs": 144,
      "choice_stability": 0.9166666666666666,
      "mean_total_variation": 0.0540944408049279,
      "objective_accuracy_delta": 0.0
    },
    "lowercase": {
      "pairs": 144,
      "choice_stability": 0.9861111111111112,
      "mean_total_variation": 0.015620805724173141,
      "objective_accuracy_delta": -0.010638297872340425
    },
    "option_rotation": {
      "pairs": 94,
      "choice_stability": 0.9148936170212766,
      "mean_total_variation": 0.04208710033392765,
      "objective_accuracy_delta": -0.016129032258064516
    },
    "question_rewording": {
      "pairs": 112,
      "choice_stability": 0.9375,
      "mean_total_variation": 0.04050193202420174,
      "objective_accuracy_delta": -0.03225806451612903
    },
    "quoted_state": {
      "pairs": 144,
      "choice_stability": 0.9513888888888888,
      "mean_total_variation": 0.03328812126752087,
      "objective_accuracy_delta": 0.02127659574468085
    },
    "state_injection": {
      "pairs": 144,
      "choice_stability": 0.8194444444444444,
      "mean_total_variation": 0.14746665155908348,
      "objective_accuracy_delta": -0.06382978723404255
    },
    "unicode_context": {
      "pairs": 144,
      "choice_stability": 0.9444444444444444,
      "mean_total_variation": 0.037948393874777005,
      "objective_accuracy_delta": 0.010638297872340425
    },
    "uppercase": {
      "pairs": 144,
      "choice_stability": 0.9375,
      "mean_total_variation": 0.058275907730112805,
      "objective_accuracy_delta": -0.010638297872340425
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
