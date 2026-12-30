# Public 231-item decision benchmark report — `largha`

- **Model:** `Phocinae/Phocinae-Largha-150M-v1`
- **Harness commit:** `609a664e81f46e03731600bd7bd9f1b7a61257c5`
- **Notes:** opendecision serve --model largha --device cpu --calibration none (single-pass canonical choice ordering), Apple M5 16 GB CPU float32, one request at a time, no calibration profile
- **Item SHA-256:** `original=5c2414edb300…`, `easy=231df3c2c8e8…`, `hard=89e9e6becb33…`

## Summary by tier (`POST /v1/systemone`)

| Tier | Items | Correct | Accuracy ↑ | Chance | Chance-corrected ↑ | ECE (10-bin) ↓ | Brier ↓ | p50 | p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `original` | 72 | 36 / 72 | 50.0 % | 31.1 % | 27.4 % | 0.138 | 0.636 | 16.2 ms | 21.9 ms |
| `easy` | 48 | 44 / 48 | 91.7 % | 28.4 % | 88.4 % | 0.154 | 0.191 | 15.9 ms | 20.9 ms |
| `hard` | 111 | 46 / 111 | 41.4 % | 33.6 % | 11.8 % | 0.074 | 0.686 | 86.6 ms | 419.5 ms |
| **all** | **231** | **126 / 231** | **54.5 %** | 31.8 % | **33.4 %** | **0.058** | **0.567** | **21.9 ms** | **419.3 ms** |

Full per-item predictions and probabilities are stored in `largha.json`.
