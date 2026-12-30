# Typed Decisions benchmark report — `lightning`

- **Model:** `Ggabc/h2o-lightning-4b-v2.0.6-mlx-4bit` (backend `lightning`, revision `bc1df1f5d81834489f2c6ff1dc6cd2c02412d702`)
- **Evaluation regime:** general zero-shot (`in_domain_train_fitted: false`, never trained on `typed-decisions`)
- **Dataset:** `LocalLLaMA/typed-decisions` @ `1f659f4ed048febea6b5db8c6f34418d8e38e527` (`test`, 400 cases / 2000 decisions)
- **Parquet SHA-256:** `4f294f218ea1da27f3efef936359389c62ea4d3973a41457732990f1d31b647c`
- **Interface:** `in-process:DecisionModel.systemone` (`device=mps`, `precision=q4`, `max_length=8192`, `calibration=none`)
- **Execution path:** `_packed_tree_logits (400 shared-prefix 5-question tree passes)`
- **Peak memory:** `3.15 GB` (`3,150,190,439` bytes; budget `<= 4.50 GB`)

## Overall (`test`, 400 cases / 2,000 decisions)

| Cases | Decisions | Correct | Accuracy ↑ | KL from gold ↓ | Brier ↓ | ECE (10-bin) ↓ | Warm case p50 | Warm case p95 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 400 | 2000 | 1362 | **0.6810** | **0.2849** | **0.1503** | **0.0342** | 501.4 ms | 620.9 ms |

## Per-workflow breakdown

| Workflow | Cases | Decisions | Accuracy ↑ | KL from gold ↓ | Brier ↓ | ECE ↓ | Case p50 | Case p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `agent_trace_observability` | 100 | 500 | 0.5780 | 0.3186 | 0.1679 | 0.0812 | 402.2 ms | 415.0 ms |
| `customer_service` | 100 | 500 | 0.7120 | 0.2747 | 0.1379 | 0.0513 | 561.7 ms | 715.6 ms |
| `invoice_processing` | 100 | 500 | 0.7680 | 0.3161 | 0.1716 | 0.0776 | 505.5 ms | 532.2 ms |
| `security_incidents` | 100 | 500 | 0.6660 | 0.2301 | 0.1239 | 0.0406 | 501.0 ms | 516.8 ms |

## Per-question-type breakdown

| Question type | Decisions | Correct | Accuracy ↑ | KL from gold ↓ | Brier ↓ | ECE ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `choice` | 600 | 393 | 0.6550 | 0.3383 | 0.1680 | 0.0586 |
| `noul` | 600 | 461 | 0.7683 | 0.1727 | 0.1279 | 0.0303 |
| `score` | 800 | 508 | 0.6350 | 0.3289 | 0.1538 | 0.0605 |
