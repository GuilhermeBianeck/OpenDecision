# Public 231-item decision benchmark report — `lightning-one-way`

- **Model:** `Ggabc/h2o-lightning-4b-v2.0.6-mlx-4bit`
- **Harness commit:** `609a664e81f46e03731600bd7bd9f1b7a61257c5`
- **Notes:** lightning v2.0.6 one-way ablation (two_way=False, cygnet-trimmed-v2, --max-length 8192), Apple M5 16 GB, one request at a time, no calibration profile
- **Item SHA-256:** `original=5c2414edb300…`, `easy=231df3c2c8e8…`, `hard=89e9e6becb33…`

## Summary by tier (`POST /v1/systemone`)

| Tier | Items | Correct | Accuracy ↑ | Chance | Chance-corrected ↑ | ECE (10-bin) ↓ | Brier ↓ | p50 | p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `original` | 72 | 68 / 72 | 94.4 % | 31.1 % | 91.9 % | 0.112 | 0.087 | 84.1 ms | 111.2 ms |
| `easy` | 48 | 48 / 48 | 100.0 % | 28.4 % | 100.0 % | 0.088 | 0.013 | 83.5 ms | 104.7 ms |
| `hard` | 111 | 85 / 111 | 76.6 % | 33.6 % | 64.7 % | 0.094 | 0.300 | 400.3 ms | 2265.4 ms |
| **all** | **231** | **201 / 231** | **87.0 %** | 31.8 % | **81.0 %** | **0.090** | **0.174** | **111.4 ms** | **1790.9 ms** |

Full per-item predictions and probabilities are stored in `lightning-one-way.json`.
