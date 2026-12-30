# Public 231-item decision benchmark report — `saif`

- **Model:** `Ggabc/saif-2b-r3-mlx-4bit`
- **Harness commit:** `609a664e81f46e03731600bd7bd9f1b7a61257c5`
- **Notes:** opendecision serve --model saif --max-length 8192 (the backend default, two_way=True, saif-di-v1), Apple M5 16 GB, one request at a time, no calibration profile
- **Item SHA-256:** `original=5c2414edb300…`, `easy=231df3c2c8e8…`, `hard=89e9e6becb33…`

## Summary by tier (`POST /v1/systemone`)

| Tier | Items | Correct | Accuracy ↑ | Chance | Chance-corrected ↑ | ECE (10-bin) ↓ | Brier ↓ | p50 | p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `original` | 72 | 71 / 72 | 98.6 % | 31.1 % | 98.0 % | 0.031 | 0.029 | 44.0 ms | 46.8 ms |
| `easy` | 48 | 48 / 48 | 100.0 % | 28.4 % | 100.0 % | 0.005 | 0.000 | 37.0 ms | 45.0 ms |
| `hard` | 111 | 70 / 111 | 63.1 % | 33.6 % | 44.4 % | 0.131 | 0.480 | 162.5 ms | 1037.7 ms |
| **all** | **231** | **189 / 231** | **81.8 %** | 31.8 % | **73.4 %** | **0.055** | **0.240** | **46.9 ms** | **788.5 ms** |

Full per-item predictions and probabilities are stored in `saif.json`.
