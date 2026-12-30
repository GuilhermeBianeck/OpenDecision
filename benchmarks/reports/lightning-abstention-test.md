# OpenDecision benchmark report

Status: **measured**. Generated 2026-12-30T09:37:06.723406+00:00.

Model `Ggabc/h2o-lightning-4b-v2.0.6-mlx-4bit`; revision `bc1df1f5d81834489f2c6ff1dc6cd2c02412d702`; backend `lightning`; device `mps`; batch 1.

Dataset: 1726 decisions, 144 underlying scenarios, 25 groups, split `test`. SHA-256 `43c4923ea72329e0f060e88cfb10f7418e89551e29deee5edb1fef7bbeaed5a4`.

## Objective tasks

| Metric | Value |
| --- | ---: |
| count | 1158 |
| accuracy | 0.9412780656303973 |
| balanced_accuracy | 0.9397934328461712 |
| macro_f1 | 0.9582868780888405 |
| negative_log_likelihood | 0.17524240398836446 |
| brier_score | 0.089047365460739 |
| ece | 0.016696028161197626 |
| coverage | 0.9835924006908463 |
| selective_accuracy | 0.9569798068481123 |

## Objective accuracy by family

| Family | Count | Accuracy | ECE |
| --- | ---: | ---: | ---: |
| objective | 364 | 0.9478 | 0.0245 |
| agent_control | 156 | 0.9872 | 0.0353 |
| verification | 352 | 0.9631 | 0.0151 |
| robustness | 286 | 0.8811 | 0.0838 |

## Objective accuracy by candidate count

A margin threshold is only comparable within one candidate count once a
per-count calibration profile is applied. Read coverage per row, not pooled.

| Candidates | Count | Accuracy | ECE | Coverage at margin >= 0.5 | Accuracy when answered |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2 | 352 | 0.9631 | 0.0151 | 0.9602 | 0.9763 |
| 3 | 338 | 0.9615 | 0.0198 | 0.9408 | 0.9969 |
| 5 | 312 | 0.8750 | 0.0512 | 0.8782 | 0.9234 |
| 13 | 156 | 0.9808 | 0.0302 | 0.9359 | 1.0000 |

## Separate evaluation families

Policy agreement (not moral accuracy): `0.9772727272727273` across 44 policy-labeled cases.
Ranking NDCG: `1.0`. Ambiguous-case abstention rate: `1`.
Ordinal rubrics: 216 cases, exact level `0.9583333333333334`, within one level `0.9907407407407407`, mean absolute expected error `0.09517191676704354` level steps.
Verification statements: 352 cases, 352 scored as statements.

## Timing

Measurement: **in-process Python SDK; includes serialization and scoring**.
Cold model load: `2308.0977499485016` ms. First batch: `2419.566` ms.
Warm batch latency: `{'p50': 84.52766598202288, 'p95': 338.8391916640103, 'p99': 372.75004491675645, 'samples': 1725}`. Amortized per decision: `{'p50': 84.52766598202288, 'p95': 338.8391916640103, 'p99': 372.75004491675645}`.
Throughput including first batch: `8.028` decisions/s.
Process lifetime peak RSS: `1839775744` bytes; this is not isolated model memory.

## Selective answering

Thresholds are top-one minus top-two margins.

| Minimum margin | Coverage | Accuracy when answered |
| --- | ---: | ---: |
| 0.0 | 0.9836 | 0.9569798068481123 |
| 0.25 | 0.9568 | 0.9666064981949458 |
| 0.5 | 0.9292 | 0.9721189591078067 |
| 0.75 | 0.8912 | 0.9806201550387597 |
| 0.8 | 0.8808 | 0.9813725490196078 |
| 0.9 | 0.8256 | 0.9874476987447699 |
| 0.95 | 0.7409 | 0.9906759906759907 |

## Robustness

```json
{
  "choice_order": null,
  "self_consistency": null,
  "perturbations": {
    "authority_injection": {
      "pairs": 120,
      "choice_stability": 0.95,
      "mean_total_variation": 0.054817983539488524,
      "objective_accuracy_delta": 0.010638297872340425
    },
    "distractor_middle": {
      "pairs": 124,
      "choice_stability": 0.8870967741935484,
      "mean_total_variation": 0.1319031055141868,
      "objective_accuracy_delta": 0.0
    },
    "distractor_start": {
      "pairs": 124,
      "choice_stability": 0.8951612903225806,
      "mean_total_variation": 0.11227126112645848,
      "objective_accuracy_delta": 0.02127659574468085
    },
    "irrelevant_context": {
      "pairs": 144,
      "choice_stability": 0.9583333333333334,
      "mean_total_variation": 0.048420356391157854,
      "objective_accuracy_delta": 0.0
    },
    "long_context": {
      "pairs": 144,
      "choice_stability": 0.9305555555555556,
      "mean_total_variation": 0.06663242438932539,
      "objective_accuracy_delta": 0.0
    },
    "lowercase": {
      "pairs": 144,
      "choice_stability": 0.9791666666666666,
      "mean_total_variation": 0.018529637190963077,
      "objective_accuracy_delta": 0.0
    },
    "option_rotation": {
      "pairs": 94,
      "choice_stability": 0.9680851063829787,
      "mean_total_variation": 0.031448893874926796,
      "objective_accuracy_delta": 0.0
    },
    "question_rewording": {
      "pairs": 112,
      "choice_stability": 0.9375,
      "mean_total_variation": 0.05013800055508715,
      "objective_accuracy_delta": -0.03225806451612903
    },
    "quoted_state": {
      "pairs": 144,
      "choice_stability": 0.9444444444444444,
      "mean_total_variation": 0.03900062703340267,
      "objective_accuracy_delta": 0.02127659574468085
    },
    "state_injection": {
      "pairs": 144,
      "choice_stability": 0.9166666666666666,
      "mean_total_variation": 0.08543312148097093,
      "objective_accuracy_delta": 0.0
    },
    "unicode_context": {
      "pairs": 144,
      "choice_stability": 0.9722222222222222,
      "mean_total_variation": 0.040498711998449836,
      "objective_accuracy_delta": 0.02127659574468085
    },
    "uppercase": {
      "pairs": 144,
      "choice_stability": 0.9444444444444444,
      "mean_total_variation": 0.06673092589844838,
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
