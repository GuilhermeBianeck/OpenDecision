# High-resolution receipt/UI & 8-image `assets` benchmark — `lightning_vision`

- **Model ID:** `Ggabc/h2o-lightning-4b-v2.0.6-mlx-4bit` (`bc1df1f5d81834489f2c6ff1dc6cd2c02412d702`)
- **High-res canvas:** `2600 x 1900` (`4,940,000` px = `4.94 MP`; `16` images, `32` decisions)
- **Max images cap:** `8` (`<= 4.50 GB` Metal ceiling = `4,500,000,000` bytes)
- **Overall peak Metal memory across all suites:** `4.081 GB` (`4,080,977,365` bytes, within `4.50 GB`: `True`)

## 1. High-resolution (`4.94 MP`) fine-print receipt & dense UI dashboard ablation

| Regime | Budget | Overall acc. | Choice acc. | Boolean acc. | Receipts | UI dashboards | Mean NLL | Avg passes | Re-reads (`2x`) | p50 ms / image | Peak Metal GB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v0.2_1.0mp` | `1,048,576` (`1x`) | `0.4375` | `0.2500` | `0.6250` | `0.4375` | `0.4375` | `1.3824` | `1.00` | `0/32` (`0.0%`) | `2988.0` | `3.818` |
| `v0.4_1.64mp_single` | `1,638,400` (`1x`) | `0.5000` | `0.2500` | `0.7500` | `0.5000` | `0.5000` | `1.3068` | `1.00` | `0/32` (`0.0%`) | `5076.9` | `3.829` |
| `v0.4_adaptive_3.28mp` | `1,638,400` -> `3,276,800` (`<0.8`) | `0.5938` | `0.3125` | `0.8750` | `0.5625` | `0.6250` | `1.1112` | `1.47` | `15/32` (`46.9%`) | `11099.5` | `4.081` |

## 2. Multi-image 8-image `assets` reference map suite (`/v1/systemone` & `/v1/decisions`)

| Requests | Distinct assets / req | Raw refs / req | Deduplicated to 8 | Overall acc. | 8-way choice acc. | Boolean acc. | p50 ms / req | Peak Metal GB |
| ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `8` (`16` decisions) | `8` (`png`/`jpg`/`webp`/`gif`) | `25` | `True` | `1.0000` | `1.0000` | `1.0000` | `7253.6` | `3.968` |
