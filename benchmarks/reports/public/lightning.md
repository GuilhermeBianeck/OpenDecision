# Public 231-item decision benchmark report — `lightning`

- **Model:** `Ggabc/h2o-lightning-4b-v2.0.6-mlx-4bit`
- **Harness commit:** `609a664e81f46e03731600bd7bd9f1b7a61257c5`
- **Notes:** opendecision serve --model lightning --max-length 8192 (the backend default, two_way=True, cygnet-trimmed-v2), Apple M5 16 GB, one request at a time, no calibration profile
- **Item SHA-256:** `original=5c2414edb300…`, `easy=231df3c2c8e8…`, `hard=89e9e6becb33…`

## Summary by tier (`POST /v1/systemone`)

| Tier | Items | Correct | Accuracy ↑ | Chance | Chance-corrected ↑ | ECE (10-bin) ↓ | Brier ↓ | p50 | p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `original` | 72 | 71 / 72 | 98.6 % | 31.1 % | 98.0 % | 0.098 | 0.053 | 83.0 ms | 109.4 ms |
| `easy` | 48 | 48 / 48 | 100.0 % | 28.4 % | 100.0 % | 0.086 | 0.012 | 81.8 ms | 104.0 ms |
| `hard` | 111 | 89 / 111 | 80.2 % | 33.6 % | 70.1 % | 0.093 | 0.299 | 414.0 ms | 2761.4 ms |
| **all** | **231** | **208 / 231** | **90.0 %** | 31.8 % | **85.4 %** | **0.093** | **0.163** | **109.4 ms** | **2088.9 ms** |

Full per-item predictions and probabilities are stored in `lightning.json`.
