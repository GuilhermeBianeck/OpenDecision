# Typed Decisions benchmark report — `largha`

- **Model:** `Phocinae/Phocinae-Largha-150M-v1` (backend `largha`, revision `a57030322df13c8c55ab7a99b8b7b176e2c5aa85`)
- **Evaluation regime:** specialist (`in_domain_train_fitted: true`, fine-tuned upstream on `typed-decisions` `train`)
- **Dataset:** `LocalLLaMA/typed-decisions` @ `1f659f4ed048febea6b5db8c6f34418d8e38e527` (`test`, 400 cases / 2000 decisions)
- **Parquet SHA-256:** `4f294f218ea1da27f3efef936359389c62ea4d3973a41457732990f1d31b647c`
- **Interface:** `in-process:DecisionModel.systemone` (`device=cpu`, `precision=float32`, `max_length=2048`, `calibration=none`)
- **Execution path:** `largha single-pass marker encoder (2000 questions)`
- **Peak memory:** `1.24 GB` (`1,239,302,144` bytes; budget `<= 4.50 GB`)

## Overall (`test`, 400 cases / 2,000 decisions)

| Cases | Decisions | Correct | Accuracy ↑ | KL from gold ↓ | Brier ↓ | ECE (10-bin) ↓ | Warm case p50 | Warm case p95 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 400 | 2000 | 1732 | **0.8660** | **0.0710** | **0.0339** | **0.2067** | 203.3 ms | 344.5 ms |

## Per-workflow breakdown

| Workflow | Cases | Decisions | Accuracy ↑ | KL from gold ↓ | Brier ↓ | ECE ↓ | Case p50 | Case p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `agent_trace_observability` | 100 | 500 | 0.8180 | 0.0672 | 0.0359 | 0.2105 | 112.5 ms | 168.4 ms |
| `customer_service` | 100 | 500 | 0.8940 | 0.0831 | 0.0360 | 0.2346 | 248.2 ms | 425.7 ms |
| `invoice_processing` | 100 | 500 | 0.9080 | 0.0843 | 0.0374 | 0.1551 | 244.3 ms | 297.3 ms |
| `security_incidents` | 100 | 500 | 0.8440 | 0.0495 | 0.0263 | 0.2264 | 195.3 ms | 242.1 ms |

## Per-question-type breakdown

| Question type | Decisions | Correct | Accuracy ↑ | KL from gold ↓ | Brier ↓ | ECE ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `choice` | 600 | 524 | 0.8733 | 0.0761 | 0.0329 | 0.2552 |
| `noul` | 600 | 544 | 0.9067 | 0.0282 | 0.0188 | 0.1256 |
| `score` | 800 | 664 | 0.8300 | 0.0993 | 0.0460 | 0.2310 |

> **Comparability & upstream disclosure note:** `Phocinae/Phocinae-Largha-150M-v1` was fine-tuned upstream on `LocalLLaMA/typed-decisions` `train` (and its upstream 2026-10-15 model card further discloses that a 500-decision correction pool in its v1.1 training mix touched part of `test`, yielding `0.9055` uncurated original-order / `0.8660` canonical-order raw `test` accuracy vs `0.791` on the benchmark maintainers' cleaned re-score). Per leaderboard rules, `train`-fitted specialist scores are reported in a separate table and are never compared against zero-shot general models (`lightning`, `saif`).
