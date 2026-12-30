# Public 231-item decision benchmark report — `qwen35-8k`

- **Model:** `mlx-community/Qwen3.5-2B-4bit`
- **Harness commit:** `609a664e81f46e03731600bd7bd9f1b7a61257c5`
- **Notes:** opendecision serve --model qwen35 --max-length 8192 (no hard-tier state truncated), Apple M-series 16 GB, one request at a time
- **Item SHA-256:** `original=5c2414edb300…`, `easy=231df3c2c8e8…`, `hard=89e9e6becb33…`

## Summary by tier (`POST /v1/systemone`)

| Tier | Items | Correct | Accuracy ↑ | Chance | Chance-corrected ↑ | ECE (10-bin) ↓ | Brier ↓ | p50 | p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `original` | 72 | 51 / 72 | 70.8 % | 31.1 % | 57.7 % | 0.125 | 0.451 | 59.0 ms | 63.7 ms |
| `easy` | 48 | 47 / 48 | 97.9 % | 28.4 % | 97.1 % | 0.043 | 0.023 | 59.3 ms | 71.1 ms |
| `hard` | 111 | 39 / 111 | 35.1 % | 33.6 % | 2.3 % | 0.330 | 0.818 | 798.7 ms | 2825.9 ms |
| **all** | **231** | **137 / 231** | **59.3 %** | 31.8 % | **40.4 %** | **0.180** | **0.538** | **71.1 ms** | **2267.0 ms** |

Full per-item predictions and probabilities are stored in `qwen35-8k.json`.
