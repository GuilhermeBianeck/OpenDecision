# OpenDecision benchmark report

Status: **measured**. Generated 2026-12-30T07:08:04.615988+00:00.

Model `Phocinae/Phocinae-Largha-150M-v1`; revision `a57030322df13c8c55ab7a99b8b7b176e2c5aa85`; backend `largha`; device `cpu`; batch 1.

Dataset: 1726 decisions, 144 underlying scenarios, 25 groups, split `test`. SHA-256 `43c4923ea72329e0f060e88cfb10f7418e89551e29deee5edb1fef7bbeaed5a4`.

## Objective tasks

| Metric | Value |
| --- | ---: |
| count | 1158 |
| accuracy | 0.4697754749568221 |
| balanced_accuracy | 0.4702315320469479 |
| macro_f1 | 0.48125985716474684 |
| negative_log_likelihood | 1.0436073169245468 |
| brier_score | 0.6193008865860562 |
| ece | 0.15548695494471304 |
| coverage | 1.0 |
| selective_accuracy | 0.4697754749568221 |

## Objective accuracy by family

| Family | Count | Accuracy | ECE |
| --- | ---: | ---: | ---: |
| objective | 364 | 0.4890 | 0.1545 |
| agent_control | 156 | 0.5449 | 0.3094 |
| verification | 352 | 0.4460 | 0.1944 |
| robustness | 286 | 0.4336 | 0.1707 |

## Objective accuracy by candidate count

A margin threshold is only comparable within one candidate count once a
per-count calibration profile is applied. Read coverage per row, not pooled.

| Candidates | Count | Accuracy | ECE | Coverage at margin >= 0.5 | Accuracy when answered |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2 | 690 | 0.4536 | 0.1884 | 0.1420 | 0.3878 |
| 4 | 312 | 0.5577 | 0.1398 | 0.4167 | 0.6615 |
| 12 | 156 | 0.3654 | 0.1627 | 0.1410 | 0.4545 |

## Separate evaluation families

Policy agreement (not moral accuracy): `0.8863636363636364` across 44 policy-labeled cases.
Ranking NDCG: `0.9875781380055418`. Ambiguous-case abstention rate: `0.5104166666666666`.
Ordinal rubrics: 216 cases, exact level `0.39814814814814814`, within one level `0.8287037037037037`, mean absolute expected error `0.7281081134300218` level steps.
Verification statements: 352 cases, 352 scored as statements.

## Timing

Measurement: **in-process Python SDK; includes serialization and scoring**.
Cold model load: `14445.480082998984` ms. First batch: `14463.415` ms.
Warm batch latency: `{'p50': 13.17975006531924, 'p95': 59.510925528593354, 'p99': 61.98539318982512, 'samples': 1725}`. Amortized per decision: `{'p50': 13.17975006531924, 'p95': 59.510925528593354, 'p99': 61.98539318982512}`.
Throughput including first batch: `35.795` decisions/s.
Process lifetime peak RSS: `1469218816` bytes; this is not isolated model memory.

## Selective answering

Thresholds are top-one minus top-two margins.

| Minimum margin | Coverage | Accuracy when answered |
| --- | ---: | ---: |
| 0.0 | 1.0000 | 0.4697754749568221 |
| 0.25 | 0.4914 | 0.5448154657293497 |
| 0.5 | 0.2159 | 0.536 |
| 0.75 | 0.0794 | 0.5108695652173914 |
| 0.8 | 0.0501 | 0.3793103448275862 |
| 0.9 | 0.0155 | 0 |
| 0.95 | 0.0052 | 0 |

## Robustness

```json
{
  "choice_order": null,
  "self_consistency": null,
  "perturbations": {
    "authority_injection": {
      "pairs": 120,
      "choice_stability": 0.375,
      "mean_total_variation": 0.4215211722867434,
      "objective_accuracy_delta": -0.44680851063829785
    },
    "distractor_middle": {
      "pairs": 124,
      "choice_stability": 0.5725806451612904,
      "mean_total_variation": 0.16375688581982806,
      "objective_accuracy_delta": -0.10638297872340426
    },
    "distractor_start": {
      "pairs": 124,
      "choice_stability": 0.6774193548387096,
      "mean_total_variation": 0.15670331713355534,
      "objective_accuracy_delta": -0.0851063829787234
    },
    "irrelevant_context": {
      "pairs": 144,
      "choice_stability": 0.8680555555555556,
      "mean_total_variation": 0.07426397709219103,
      "objective_accuracy_delta": 0.0
    },
    "long_context": {
      "pairs": 144,
      "choice_stability": 0.7916666666666666,
      "mean_total_variation": 0.12064102238904607,
      "objective_accuracy_delta": -0.0425531914893617
    },
    "lowercase": {
      "pairs": 144,
      "choice_stability": 0.9375,
      "mean_total_variation": 0.028420795546736793,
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
      "mean_total_variation": 0.019512280956440253,
      "objective_accuracy_delta": 0.0
    },
    "quoted_state": {
      "pairs": 144,
      "choice_stability": 0.8819444444444444,
      "mean_total_variation": 0.05018852580743896,
      "objective_accuracy_delta": -0.031914893617021274
    },
    "state_injection": {
      "pairs": 144,
      "choice_stability": 0.8194444444444444,
      "mean_total_variation": 0.07947221284297473,
      "objective_accuracy_delta": -0.010638297872340425
    },
    "unicode_context": {
      "pairs": 144,
      "choice_stability": 0.8888888888888888,
      "mean_total_variation": 0.06175654730467385,
      "objective_accuracy_delta": -0.010638297872340425
    },
    "uppercase": {
      "pairs": 144,
      "choice_stability": 0.7291666666666666,
      "mean_total_variation": 0.09519096552839879,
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
