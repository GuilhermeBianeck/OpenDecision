# OpenDecision benchmark report

Status: **measured**. Generated 2026-12-30T07:10:10.931558+00:00.

Model `Phocinae/Phocinae-Largha-150M-v1`; revision `a57030322df13c8c55ab7a99b8b7b176e2c5aa85`; backend `largha`; device `cpu`; batch 1.

Dataset: 1726 decisions, 144 underlying scenarios, 25 groups, split `test`. SHA-256 `43c4923ea72329e0f060e88cfb10f7418e89551e29deee5edb1fef7bbeaed5a4`.

## Objective tasks

| Metric | Value |
| --- | ---: |
| count | 1158 |
| accuracy | 0.4697754749568221 |
| balanced_accuracy | 0.4702315320469479 |
| macro_f1 | 0.48125985716474684 |
| negative_log_likelihood | 0.9865473320534444 |
| brier_score | 0.5739460803518964 |
| ece | 0.09030908997074506 |
| coverage | 1.0 |
| selective_accuracy | 0.4697754749568221 |

## Objective accuracy by family

| Family | Count | Accuracy | ECE |
| --- | ---: | ---: | ---: |
| objective | 364 | 0.4890 | 0.2191 |
| agent_control | 156 | 0.5449 | 0.2159 |
| verification | 352 | 0.4460 | 0.0667 |
| robustness | 286 | 0.4336 | 0.0807 |

## Objective accuracy by candidate count

A margin threshold is only comparable within one candidate count once a
per-count calibration profile is applied. Read coverage per row, not pooled.

| Candidates | Count | Accuracy | ECE | Coverage at margin >= 0.5 | Accuracy when answered |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2 | 690 | 0.4536 | 0.0599 | 0.0000 |  |
| 4 | 312 | 0.5577 | 0.1669 | 0.1603 | 0.5800 |
| 12 | 156 | 0.3654 | 0.2005 | 0.0833 | 0.1538 |

## Separate evaluation families

Policy agreement (not moral accuracy): `0.8863636363636364` across 44 policy-labeled cases.
Ranking NDCG: `0.9875781380055418`. Ambiguous-case abstention rate: `1`.
Ordinal rubrics: 216 cases, exact level `0.39814814814814814`, within one level `0.8287037037037037`, mean absolute expected error `0.7023741284007483` level steps.
Verification statements: 352 cases, 352 scored as statements.

## Timing

Measurement: **in-process Python SDK; includes serialization and scoring**.
Cold model load: `3984.6490420168266` ms. First batch: `4010.703` ms.
Warm batch latency: `{'p50': 13.096833019517362, 'p95': 59.606791962869465, 'p99': 62.903641145676374, 'samples': 1725}`. Amortized per decision: `{'p50': 13.096833019517362, 'p95': 59.606791962869465, 'p99': 62.903641145676374}`.
Throughput including first batch: `45.781` decisions/s.
Process lifetime peak RSS: `1440186368` bytes; this is not isolated model memory.

## Selective answering

Thresholds are top-one minus top-two margins.

| Minimum margin | Coverage | Accuracy when answered |
| --- | ---: | ---: |
| 0.0 | 1.0000 | 0.4697754749568221 |
| 0.25 | 0.1442 | 0.6407185628742516 |
| 0.5 | 0.0544 | 0.49206349206349204 |
| 0.75 | 0.0104 | 0 |
| 0.8 | 0.0052 | 0 |
| 0.9 | 0.0000 | None |
| 0.95 | 0.0000 | None |

## Robustness

```json
{
  "choice_order": null,
  "self_consistency": null,
  "perturbations": {
    "authority_injection": {
      "pairs": 120,
      "choice_stability": 0.375,
      "mean_total_variation": 0.2476480942087849,
      "objective_accuracy_delta": -0.44680851063829785
    },
    "distractor_middle": {
      "pairs": 124,
      "choice_stability": 0.6370967741935484,
      "mean_total_variation": 0.07931722653872525,
      "objective_accuracy_delta": -0.10638297872340426
    },
    "distractor_start": {
      "pairs": 124,
      "choice_stability": 0.717741935483871,
      "mean_total_variation": 0.08147880687908933,
      "objective_accuracy_delta": -0.0851063829787234
    },
    "irrelevant_context": {
      "pairs": 144,
      "choice_stability": 0.8958333333333334,
      "mean_total_variation": 0.034057695723912984,
      "objective_accuracy_delta": 0.0
    },
    "long_context": {
      "pairs": 144,
      "choice_stability": 0.8263888888888888,
      "mean_total_variation": 0.051396520008866464,
      "objective_accuracy_delta": -0.0425531914893617
    },
    "lowercase": {
      "pairs": 144,
      "choice_stability": 0.9513888888888888,
      "mean_total_variation": 0.012327787396735658,
      "objective_accuracy_delta": -0.010638297872340425
    },
    "option_rotation": {
      "pairs": 94,
      "choice_stability": 1,
      "mean_total_variation": 0.0,
      "objective_accuracy_delta": 0.0
    },
    "question_rewording": {
      "pairs": 112,
      "choice_stability": 0.9375,
      "mean_total_variation": 0.00944212709906567,
      "objective_accuracy_delta": 0.0
    },
    "quoted_state": {
      "pairs": 144,
      "choice_stability": 0.8958333333333334,
      "mean_total_variation": 0.02127109733147438,
      "objective_accuracy_delta": -0.031914893617021274
    },
    "state_injection": {
      "pairs": 144,
      "choice_stability": 0.8472222222222222,
      "mean_total_variation": 0.03265613137141749,
      "objective_accuracy_delta": -0.010638297872340425
    },
    "unicode_context": {
      "pairs": 144,
      "choice_stability": 0.9166666666666666,
      "mean_total_variation": 0.023146690443966694,
      "objective_accuracy_delta": -0.010638297872340425
    },
    "uppercase": {
      "pairs": 144,
      "choice_stability": 0.7638888888888888,
      "mean_total_variation": 0.048909347780687576,
      "objective_accuracy_delta": -0.06382978723404255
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
