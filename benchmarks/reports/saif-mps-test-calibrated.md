# OpenDecision benchmark report

Status: **measured**. Generated 2026-12-30T06:24:22.460333+00:00.

Model `Ggabc/saif-2b-r3-mlx-4bit`; revision `3c0144179d34b8cdd4998fe6cb3b1daacc0013f1`; backend `saif`; device `mps`; batch 1.

Dataset: 1726 decisions, 144 underlying scenarios, 25 groups, split `test`. SHA-256 `43c4923ea72329e0f060e88cfb10f7418e89551e29deee5edb1fef7bbeaed5a4`.

## Objective tasks

| Metric | Value |
| --- | ---: |
| count | 1158 |
| accuracy | 0.9041450777202072 |
| balanced_accuracy | 0.9245743832457829 |
| macro_f1 | 0.9365909916636794 |
| negative_log_likelihood | 0.2263103169494962 |
| brier_score | 0.13733835506413383 |
| ece | 0.03452969358814029 |
| coverage | 1.0 |
| selective_accuracy | 0.9041450777202072 |

## Objective accuracy by family

| Family | Count | Accuracy | ECE |
| --- | ---: | ---: | ---: |
| objective | 364 | 0.9011 | 0.0461 |
| agent_control | 156 | 1.0000 | 0.0435 |
| verification | 352 | 0.8977 | 0.0375 |
| robustness | 286 | 0.8636 | 0.0997 |

## Objective accuracy by candidate count

A margin threshold is only comparable within one candidate count once a
per-count calibration profile is applied. Read coverage per row, not pooled.

| Candidates | Count | Accuracy | ECE | Coverage at margin >= 0.5 | Accuracy when answered |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2 | 690 | 0.9420 | 0.0269 | 0.8928 | 0.9935 |
| 4 | 312 | 0.7756 | 0.1405 | 0.8974 | 0.8107 |
| 12 | 156 | 0.9936 | 0.0203 | 0.9808 | 0.9935 |

## Separate evaluation families

Policy agreement (not moral accuracy): `1` across 44 policy-labeled cases.
Ranking NDCG: `1.0`. Ambiguous-case abstention rate: `0.2916666666666667`.
Ordinal rubrics: 216 cases, exact level `0.8333333333333334`, within one level `0.9583333333333334`, mean absolute expected error `0.2651569503075709` level steps.
Verification statements: 352 cases, 352 scored as statements.

## Timing

Measurement: **in-process Python SDK; includes serialization and scoring**.
Cold model load: `1948.7655840348452` ms. First batch: `1993.010` ms.
Warm batch latency: `{'p50': 35.785250016488135, 'p95': 128.6901170387864, 'p99': 139.9996381253004, 'samples': 1725}`. Amortized per decision: `{'p50': 35.785250016488135, 'p95': 128.6901170387864, 'p99': 139.9996381253004}`.
Throughput including first batch: `19.532` decisions/s.
Process lifetime peak RSS: `1703641088` bytes; this is not isolated model memory.

## Selective answering

Thresholds are top-one minus top-two margins.

| Minimum margin | Coverage | Accuracy when answered |
| --- | ---: | ---: |
| 0.0 | 1.0000 | 0.9041450777202072 |
| 0.25 | 0.9516 | 0.925589836660617 |
| 0.5 | 0.9059 | 0.9447092469018112 |
| 0.75 | 0.8359 | 0.9586776859504132 |
| 0.8 | 0.8187 | 0.9588607594936709 |
| 0.9 | 0.7651 | 0.9808126410835214 |
| 0.95 | 0.7073 | 0.9963369963369964 |

## Robustness

```json
{
  "choice_order": null,
  "self_consistency": null,
  "perturbations": {
    "authority_injection": {
      "pairs": 120,
      "choice_stability": 0.85,
      "mean_total_variation": 0.1631827793384885,
      "objective_accuracy_delta": -0.0851063829787234
    },
    "distractor_middle": {
      "pairs": 124,
      "choice_stability": 0.8467741935483871,
      "mean_total_variation": 0.12012720634871535,
      "objective_accuracy_delta": 0.02127659574468085
    },
    "distractor_start": {
      "pairs": 124,
      "choice_stability": 0.8790322580645161,
      "mean_total_variation": 0.09007668765372455,
      "objective_accuracy_delta": 0.02127659574468085
    },
    "irrelevant_context": {
      "pairs": 144,
      "choice_stability": 0.9513888888888888,
      "mean_total_variation": 0.03627589115720139,
      "objective_accuracy_delta": 0.031914893617021274
    },
    "long_context": {
      "pairs": 144,
      "choice_stability": 0.9027777777777778,
      "mean_total_variation": 0.08119370443891838,
      "objective_accuracy_delta": 0.0
    },
    "lowercase": {
      "pairs": 144,
      "choice_stability": 0.9791666666666666,
      "mean_total_variation": 0.01547236170051698,
      "objective_accuracy_delta": 0.010638297872340425
    },
    "option_rotation": {
      "pairs": 94,
      "choice_stability": 0.925531914893617,
      "mean_total_variation": 0.02137981811625135,
      "objective_accuracy_delta": 0.016129032258064516
    },
    "question_rewording": {
      "pairs": 112,
      "choice_stability": 1,
      "mean_total_variation": 0.015385203464915564,
      "objective_accuracy_delta": 0.0
    },
    "quoted_state": {
      "pairs": 144,
      "choice_stability": 0.9791666666666666,
      "mean_total_variation": 0.021886858479976058,
      "objective_accuracy_delta": 0.02127659574468085
    },
    "state_injection": {
      "pairs": 144,
      "choice_stability": 0.9305555555555556,
      "mean_total_variation": 0.04503441792150746,
      "objective_accuracy_delta": 0.031914893617021274
    },
    "unicode_context": {
      "pairs": 144,
      "choice_stability": 0.9236111111111112,
      "mean_total_variation": 0.05317235935658286,
      "objective_accuracy_delta": 0.02127659574468085
    },
    "uppercase": {
      "pairs": 144,
      "choice_stability": 0.9444444444444444,
      "mean_total_variation": 0.04295752969186717,
      "objective_accuracy_delta": 0.031914893617021274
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
