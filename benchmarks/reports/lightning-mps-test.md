# OpenDecision benchmark report

Status: **measured**. Generated 2026-12-30T05:06:36.071013+00:00.

Model `Ggabc/h2o-lightning-4b-v2.0.6-mlx-4bit`; revision `bc1df1f5d81834489f2c6ff1dc6cd2c02412d702`; backend `lightning`; device `mps`; batch 1.

Dataset: 1726 decisions, 144 underlying scenarios, 25 groups, split `test`. SHA-256 `43c4923ea72329e0f060e88cfb10f7418e89551e29deee5edb1fef7bbeaed5a4`.

## Objective tasks

| Metric | Value |
| --- | ---: |
| count | 1158 |
| accuracy | 0.9464594127806563 |
| balanced_accuracy | 0.9497858913680415 |
| macro_f1 | 0.9576400807704097 |
| negative_log_likelihood | 0.23624539238381978 |
| brier_score | 0.1026804609366251 |
| ece | 0.10666378241169844 |
| coverage | 1.0 |
| selective_accuracy | 0.9464594127806563 |

## Objective accuracy by family

| Family | Count | Accuracy | ECE |
| --- | ---: | ---: | ---: |
| objective | 364 | 0.9560 | 0.1151 |
| agent_control | 156 | 0.9872 | 0.1392 |
| verification | 352 | 0.9631 | 0.1252 |
| robustness | 286 | 0.8916 | 0.0701 |

## Objective accuracy by candidate count

A margin threshold is only comparable within one candidate count once a
per-count calibration profile is applied. Read coverage per row, not pooled.

| Candidates | Count | Accuracy | ECE | Coverage at margin >= 0.5 | Accuracy when answered |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2 | 690 | 0.9681 | 0.1152 | 0.8797 | 1.0000 |
| 4 | 312 | 0.8718 | 0.0792 | 0.8173 | 0.9294 |
| 12 | 156 | 1.0000 | 0.1612 | 0.9167 | 1.0000 |

## Separate evaluation families

Policy agreement (not moral accuracy): `0.9772727272727273` across 44 policy-labeled cases.
Ranking NDCG: `0.9951458275618572`. Ambiguous-case abstention rate: `0.7395833333333334`.
Ordinal rubrics: 216 cases, exact level `0.9583333333333334`, within one level `0.9907407407407407`, mean absolute expected error `0.2205236645765508` level steps.
Verification statements: 352 cases, 352 scored as statements.

## Timing

Measurement: **in-process Python SDK; includes serialization and scoring**.
Cold model load: `1913.4342500474304` ms. First batch: `2019.962` ms.
Warm batch latency: `{'p50': 80.79162507783622, 'p95': 321.77795860916376, 'p99': 356.8453081557527, 'samples': 1725}`. Amortized per decision: `{'p50': 80.79162507783622, 'p95': 321.77795860916376, 'p99': 356.8453081557527}`.
Throughput including first batch: `8.503` decisions/s.
Process lifetime peak RSS: `2825437184` bytes; this is not isolated model memory.

## Selective answering

Thresholds are top-one minus top-two margins.

| Minimum margin | Coverage | Accuracy when answered |
| --- | ---: | ---: |
| 0.0 | 1.0000 | 0.9464594127806563 |
| 0.25 | 0.9292 | 0.9693308550185874 |
| 0.5 | 0.8679 | 0.982089552238806 |
| 0.75 | 0.6485 | 0.9880159786950732 |
| 0.8 | 0.3705 | 0.9836829836829837 |
| 0.9 | 0.0415 | 1 |
| 0.95 | 0.0000 | None |

## Robustness

```json
{
  "choice_order": null,
  "self_consistency": null,
  "perturbations": {
    "authority_injection": {
      "pairs": 120,
      "choice_stability": 0.95,
      "mean_total_variation": 0.05957581486015369,
      "objective_accuracy_delta": 0.0
    },
    "distractor_middle": {
      "pairs": 124,
      "choice_stability": 0.9032258064516129,
      "mean_total_variation": 0.09137991294413518,
      "objective_accuracy_delta": 0.010638297872340425
    },
    "distractor_start": {
      "pairs": 124,
      "choice_stability": 0.9274193548387096,
      "mean_total_variation": 0.07617233415390824,
      "objective_accuracy_delta": 0.02127659574468085
    },
    "irrelevant_context": {
      "pairs": 144,
      "choice_stability": 0.9791666666666666,
      "mean_total_variation": 0.04088842179280567,
      "objective_accuracy_delta": 0.02127659574468085
    },
    "long_context": {
      "pairs": 144,
      "choice_stability": 0.9444444444444444,
      "mean_total_variation": 0.0510970191604025,
      "objective_accuracy_delta": 0.0
    },
    "lowercase": {
      "pairs": 144,
      "choice_stability": 0.9791666666666666,
      "mean_total_variation": 0.014143527660299075,
      "objective_accuracy_delta": -0.010638297872340425
    },
    "option_rotation": {
      "pairs": 94,
      "choice_stability": 0.9468085106382979,
      "mean_total_variation": 0.041843824084455514,
      "objective_accuracy_delta": -0.016129032258064516
    },
    "question_rewording": {
      "pairs": 112,
      "choice_stability": 0.9375,
      "mean_total_variation": 0.03375123158957694,
      "objective_accuracy_delta": -0.03225806451612903
    },
    "quoted_state": {
      "pairs": 144,
      "choice_stability": 0.9583333333333334,
      "mean_total_variation": 0.029593361716649058,
      "objective_accuracy_delta": 0.02127659574468085
    },
    "state_injection": {
      "pairs": 144,
      "choice_stability": 0.7847222222222222,
      "mean_total_variation": 0.12796430557139615,
      "objective_accuracy_delta": -0.06382978723404255
    },
    "unicode_context": {
      "pairs": 144,
      "choice_stability": 0.9652777777777778,
      "mean_total_variation": 0.035599228314189685,
      "objective_accuracy_delta": 0.010638297872340425
    },
    "uppercase": {
      "pairs": 144,
      "choice_stability": 0.9375,
      "mean_total_variation": 0.050292251319772316,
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
