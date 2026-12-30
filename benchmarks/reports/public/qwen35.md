# Public 231-item decision benchmark report — `qwen35`

- **Model:** `mlx-community/Qwen3.5-2B-4bit`
- **Harness commit:** `609a664e81f46e03731600bd7bd9f1b7a61257c5`
- **Notes:** opendecision serve --model qwen35 (default 2048-token context), Apple M-series 16 GB, one request at a time
- **Item SHA-256:** `original=5c2414edb300…`, `easy=231df3c2c8e8…`, `hard=89e9e6becb33…`

## Summary by tier (`POST /v1/systemone`)

| Tier | Items | Correct | Accuracy ↑ | Chance | Chance-corrected ↑ | ECE (10-bin) ↓ | Brier ↓ | p50 | p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `original` | 72 | 51 / 72 | 70.8 % | 31.1 % | 57.7 % | 0.125 | 0.451 | 61.9 ms | 64.3 ms |
| `easy` | 48 | 47 / 48 | 97.9 % | 28.4 % | 97.1 % | 0.043 | 0.023 | 63.5 ms | 75.1 ms |
| `hard` | 111 | 41 / 111 | 36.9 % | 33.6 % | 5.0 % | 0.311 | 0.812 | 354.7 ms | 740.5 ms |
| **all** | **231** | **139 / 231** | **60.2 %** | 31.8 % | **41.6 %** | **0.177** | **0.535** | **74.7 ms** | **635.9 ms** |

Full per-item predictions and probabilities are stored in `qwen35.json`.
