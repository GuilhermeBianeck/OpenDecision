# Public 231-item decision benchmark report — `lightning-2k`

- **Model:** `netprojects/h2o-lightning-4b-mlx-q4`
- **Harness commit:** `609a664e81f46e03731600bd7bd9f1b7a61257c5`
- **Notes:** opendecision serve --model lightning --max-length 2048, Apple M5 16 GB, one request at a time, no calibration profile
- **Item SHA-256:** `original=5c2414edb300…`, `easy=231df3c2c8e8…`, `hard=89e9e6becb33…`

## Summary by tier (`POST /v1/systemone`)

| Tier | Items | Correct | Accuracy ↑ | Chance | Chance-corrected ↑ | ECE (10-bin) ↓ | Brier ↓ | p50 | p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `original` | 72 | 72 / 72 | 100.0 % | 31.1 % | 100.0 % | 0.135 | 0.039 | 140.5 ms | 145.9 ms |
| `easy` | 48 | 48 / 48 | 100.0 % | 28.4 % | 100.0 % | 0.087 | 0.012 | 137.7 ms | 141.9 ms |
| `hard` | 111 | 77 / 111 | 69.4 % | 33.6 % | 53.9 % | 0.055 | 0.399 | 452.3 ms | 1462.6 ms |
| **all** | **231** | **197 / 231** | **85.3 %** | 31.8 % | **78.4 %** | **0.072** | **0.206** | **146.3 ms** | **1457.0 ms** |

Full per-item predictions and probabilities are stored in `lightning-2k.json`.
