# Typed Decisions benchmark report — `saif`

- **Model:** `Ggabc/saif-2b-r3-mlx-4bit` (backend `saif`, revision `3c0144179d34b8cdd4998fe6cb3b1daacc0013f1`)
- **Evaluation regime:** general zero-shot (`in_domain_train_fitted: false`, never trained on `typed-decisions`)
- **Dataset:** `LocalLLaMA/typed-decisions` @ `1f659f4ed048febea6b5db8c6f34418d8e38e527` (`test`, 400 cases / 2000 decisions)
- **Parquet SHA-256:** `4f294f218ea1da27f3efef936359389c62ea4d3973a41457732990f1d31b647c`
- **Interface:** `in-process:DecisionModel.systemone` (`device=mps`, `precision=q4`, `max_length=8192`, `calibration=none`)
- **Execution path:** `_packed_tree_logits (400 shared-prefix 5-question tree passes)`
- **Peak memory:** `1.79 GB` (`1,786,123,517` bytes; budget `<= 4.50 GB`)

## Overall (`test`, 400 cases / 2,000 decisions)

| Cases | Decisions | Correct | Accuracy ↑ | KL from gold ↓ | Brier ↓ | ECE (10-bin) ↓ | Warm case p50 | Warm case p95 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 400 | 2000 | 1255 | **0.6275** | **0.2653** | **0.1460** | **0.0412** | 221.2 ms | 266.7 ms |

## Per-workflow breakdown

| Workflow | Cases | Decisions | Accuracy ↑ | KL from gold ↓ | Brier ↓ | ECE ↓ | Case p50 | Case p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `agent_trace_observability` | 100 | 500 | 0.5140 | 0.2443 | 0.1335 | 0.0357 | 162.1 ms | 172.4 ms |
| `customer_service` | 100 | 500 | 0.7000 | 0.2473 | 0.1286 | 0.0532 | 240.7 ms | 300.2 ms |
| `invoice_processing` | 100 | 500 | 0.6660 | 0.3447 | 0.2065 | 0.0627 | 230.3 ms | 239.7 ms |
| `security_incidents` | 100 | 500 | 0.6300 | 0.2249 | 0.1153 | 0.0763 | 217.8 ms | 232.0 ms |

## Per-question-type breakdown

| Question type | Decisions | Correct | Accuracy ↑ | KL from gold ↓ | Brier ↓ | ECE ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `choice` | 600 | 378 | 0.6300 | 0.3031 | 0.1441 | 0.0743 |
| `noul` | 600 | 421 | 0.7017 | 0.2705 | 0.1909 | 0.0734 |
| `score` | 800 | 456 | 0.5700 | 0.2330 | 0.1137 | 0.0309 |
