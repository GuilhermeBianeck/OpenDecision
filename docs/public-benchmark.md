# Public decision benchmarks

OpenDecision evaluates models unmodified through `POST /v1/systemone` on two
independent public suites, without fitting `core.jsonl` temperature profiles
(`--calibration none`):

1. **JevBench public (`231` items)** across `original` (`72`), `easy` (`48`),
   and `hard` (`111` multi-step policy, numeric, temporal, and probability
   decisions up to ~4,000 tokens).
2. **`LocalLLaMA/typed-decisions` (`test`: `400` cases, `2,000` decisions)**
   across four enterprise workflows (`agent_trace_observability`,
   `customer_service`, `invoice_processing`, `security_incidents`), five typed
   questions (`choice`, `noul`, `score`) per shared state.

Every JSON report and its Markdown companion summary live in
[`benchmarks/reports/public/`](../benchmarks/reports/public/). Exact commands,
commit SHAs, and dataset SHA-256 checksums are documented in
[reproducible benchmark submissions](submissions.md).

---

## 1. JevBench public (`231` items)

### Method

- The MIT harness's own `/v1/systemone` adapter, unmodified, at commit
  `609a664e81f46e03731600bd7bd9f1b7a61257c5`; each report records the SHA-256
  of every tier file.
- A local server (`opendecision serve`), one request at a time, on a 16 GB
  Apple M5 Mac. Latency is caller-side HTTP wall time.
- An invalid or failed answer counts as wrong (`0` occurred).
- *Chance-corrected* accuracy is `(accuracy − chance) / (1 − chance)`, where
  `chance` is the mean of `1 / options` over a tier's items. ECE is top-label
  over 10 equal-width bins.
- [`scripts/public_benchmark.py`](../scripts/public_benchmark.py) writes each
  committed `.json` and `.md` report pair.

### Results

`largha` (`Phocinae/Phocinae-Largha-150M-v1`), the 144.3M single-pass encoder
and portable CPU / low-VRAM `auto` default, on CPU (`float32`, canonical
choice ordering, 2,048-token default context;
[`largha.md`](../benchmarks/reports/public/largha.md),
[`largha.json`](../benchmarks/reports/public/largha.json)):

| Tier | Correct | Accuracy | Chance | Chance-corrected | ECE | p50 | p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| original | 36 / 72 | 50.0 % | 31.1 % | 27.4 % | 0.138 | 16.2 ms | 21.9 ms |
| easy | 44 / 48 | 91.7 % | 28.4 % | 88.4 % | 0.154 | 15.9 ms | 20.9 ms |
| hard | 46 / 111 | 41.4 % | 33.6 % | 11.8 % | 0.074 | 86.6 ms | 419.5 ms |
| **all** | **126 / 231** | **54.5 %** | 31.8 % | 33.4 % | **0.058** | **21.9 ms** | 419.3 ms |

`qwen35`, the general 2B instruction baseline (retained as an explicit alias),
at its default 2,048-token context
([`qwen35.md`](../benchmarks/reports/public/qwen35.md)):

| Tier | Correct | Accuracy | Chance | Chance-corrected | ECE | p50 | p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| original | 51 / 72 | 70.8 % | 31.1 % | 57.7 % | 0.125 | 61.9 ms | 64.3 ms |
| easy | 47 / 48 | 97.9 % | 28.4 % | 97.1 % | 0.043 | 63.5 ms | 75.1 ms |
| hard | 41 / 111 | 36.9 % | 33.6 % | 5.0 % | 0.311 | 354.7 ms | 740.5 ms |
| **all** | **139 / 231** | **60.2 %** | 31.8 % | 41.6 % | 0.177 | 74.7 ms | 635.9 ms |

Raising `qwen35` to `--max-length 8192`
([`qwen35-8k.md`](../benchmarks/reports/public/qwen35-8k.md)) scores `137 / 231`
(`59.3 %`, `799 ms` hard p50): truncation is not what limits the hard tier.

`saif` (`Ggabc/saif-2b-r3-mlx-4bit`), the pure-text Apache-2.0 decision-merged
2B backend and low-memory Apple-silicon `auto` fallback (`two_way=True`,
`saif-di-v1`, 8,192-token context;
[`saif.md`](../benchmarks/reports/public/saif.md),
[`saif.json`](../benchmarks/reports/public/saif.json)):

| Tier | Correct | Accuracy | Chance-corrected | ECE | p50 | p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| original | 71 / 72 | 98.6 % | 98.0 % | 0.031 | 44.3 ms | 46.8 ms |
| easy | 48 / 48 | 100.0 % | 100.0 % | 0.005 | 37.3 ms | 44.7 ms |
| hard | 70 / 111 | 63.1 % | 44.4 % | 0.131 | 162.8 ms | 1,038.3 ms |
| **all** | **189 / 231** | **81.8 %** | **73.4 %** | **0.055** | **46.9 ms** | **788.5 ms** |

`lightning` (`Ggabc/h2o-lightning-4b-v2.0.6-mlx-4bit`, `v2.0.6`), the
decision-trained 4B Apple-silicon default (`two_way=True`, `cygnet-trimmed-v2`,
8,192-token context;
[`lightning.md`](../benchmarks/reports/public/lightning.md),
[`lightning.json`](../benchmarks/reports/public/lightning.json)):

| Tier | Correct | Accuracy | Chance-corrected | ECE | p50 | p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| original | 71 / 72 | 98.6 % | 98.0 % | 0.098 | 83.0 ms | 109.4 ms |
| easy | 48 / 48 | 100.0 % | 100.0 % | 0.086 | 81.8 ms | 104.0 ms |
| hard | 89 / 111 | 80.2 % | 70.1 % | 0.093 | 414.0 ms | 2,761.4 ms |
| **all** | **208 / 231** | **90.0 %** | **85.4 %** | 0.093 | 109.4 ms | 2,088.9 ms |

One-way causal ablation on the same `v2.0.6` checkpoint (`two_way=False`,
`cygnet-trimmed-v2`,
[`lightning-one-way.md`](../benchmarks/reports/public/lightning-one-way.md)):

| Tier | Two-way (`default`) | One-way (`two_way=False`) | Two-way Δ |
| --- | ---: | ---: | ---: |
| original | 71 / 72 (98.6 %) | 68 / 72 (94.4 %) | +3 (+4.2 pp) |
| easy | 48 / 48 (100.0 %) | 48 / 48 (100.0 %) | 0 (0.0 pp) |
| hard | 89 / 111 (80.2 %) | 85 / 111 (76.6 %) | +4 (+3.6 pp) |
| **all** | **208 / 231 (90.0 %)** | **201 / 231 (87.0 %)** | **+7 (+3.0 pp)** |

Peak Metal memory at `4,096` tokens (two-way) was `4.21 GB` (`4.12 GB` at
`8,192` tokens), well within the `4.50 GB` budget on a 16 GB Apple M5.

Opt-in conditional prefill re-reading (`--reread-below 0.90 --reread-max-tokens
2000`, repeating the user turn across `"Read the same input again before
answering:"` and averaging `0.5 * (p_1 + p_2)` on uncertain `choice` and
`noul`/`boolean` prompts with `0` generated tokens;
[`lightning-reread-ablation.md`](../benchmarks/reports/lightning-reread-ablation.md))
lowers JevBench 231 Brier (`0.1626 -> 0.1583`) and 10-bin ECE (`0.0930 ->
0.0851`; `hard` ECE `0.0930 -> 0.0798`), while `two_way=True` already captures
bidirectional state-option interactions in one pass (`208 / 231` at `116.4 ms`
HTTP `p50` vs `206 / 231` at `268.9 ms` when `47.6 %` of soft-distilled items
fall under `0.90`; `--reread-below 0.70` triggers on `10.4 %` of items at
`+9.2 %` `p50` with `0.0847` ECE). Re-reading therefore stays off by default
(`reread_below=None`) and is exposed as an explicit opt-in lever on Python, CLI,
and `opendecision serve`, with second-pass tokens reported in
`usage.processed_input_tokens`.

---

## 2. `LocalLLaMA/typed-decisions` (`400` cases, `2,000` decisions)

### Method

- Dataset `LocalLLaMA/typed-decisions` at revision
  `1f659f4ed048febea6b5db8c6f34418d8e38e527`
  (`all/test-00000-of-00001.parquet`, SHA-256
  `4f294f218ea1da27f3efef936359389c62ea4d3973a41457732990f1d31b647c`), scored
  with [`scripts/typed_decisions_benchmark.py`](../scripts/typed_decisions_benchmark.py)
  using the exact metrics of `bench/score_with_jobs.py`: top-1 accuracy against
  gold argmax, `KL(gold || pred)` (`1e-9` floor), multi-class Brier score
  against the soft 3-sample teacher gold distribution, and 10-bin top-label ECE.
- Each case sends one structured JSON `state` and all **five** typed questions
  (`choice`, `noul`, `score`) in a single `DecisionModel.systemone(...)` call.
  On `lightning` and `saif`, all 400 five-question calls execute through the
  single-pass shared-prefix `_packed_tree_logits` fast path (`1` tree-masked
  weight-stream pass per 5-question case).
- Reference benchmarks published by the dataset authors: `0.470` label-frequency
  prior, `0.704` perfect latent-factor recovery, and `0.735` teacher
  self-agreement. Per the dataset rules, **general zero-shot models** and
  **`train`-fitted specialists** are separated below and must not be compared
  directly.

### Zero-shot general models (`in_domain_train_fitted: false`)

Neither `lightning` nor `saif` has seen `LocalLLaMA/typed-decisions` workflows
or question schemas during training:

| Model | Accuracy ↑ | KL from gold ↓ | Brier ↓ | ECE (10-bin) ↓ | Warm case p50 (`5` q) | Per-decision p50 | Peak Metal RAM | Report |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `lightning` (`v2.0.6`, 4B Q4) | **0.6810** (`1,362 / 2,000`) | 0.2849 | 0.1503 | **0.0342** | 501.4 ms | 100.3 ms | 3.15 GB | [`typed-decisions-lightning.md`](../benchmarks/reports/public/typed-decisions-lightning.md) |
| `saif` (`saif-2b-r3`, 2B Q4) | **0.6275** (`1,255 / 2,000`) | **0.2653** | **0.1460** | **0.0412** | **221.2 ms** | **44.2 ms** | **1.79 GB** | [`typed-decisions-saif.md`](../benchmarks/reports/public/typed-decisions-saif.md) |

Zero-shot breakdown by workflow (`500` decisions each) and primitive:

| Slice | `lightning` Acc | `lightning` KL / ECE | `saif` Acc | `saif` KL / ECE |
| --- | ---: | ---: | ---: | ---: |
| `agent_trace_observability` (`500`) | **0.5780** | 0.3186 / 0.0812 | 0.5140 | 0.2443 / 0.0357 |
| `customer_service` (`500`) | **0.7120** | 0.2747 / 0.0513 | 0.7000 | 0.2473 / 0.0532 |
| `invoice_processing` (`500`) | **0.7680** | 0.3161 / 0.0776 | 0.6660 | 0.3447 / 0.0627 |
| `security_incidents` (`500`) | **0.6660** | 0.2301 / 0.0406 | 0.6300 | 0.2249 / 0.0763 |
| `choice` (`600`) | **0.6550** | 0.3383 / 0.0586 | 0.6300 | 0.3031 / 0.0743 |
| `noul` (`600`) | **0.7683** | 0.1727 / 0.0303 | 0.7017 | 0.2705 / 0.0734 |
| `score` (`800`) | **0.6350** | 0.3289 / 0.0605 | 0.5700 | 0.2330 / 0.0309 |

### `train`-fitted specialist models (`in_domain_train_fitted: true`)

*Not comparable with zero-shot models above.* `Phocinae/Phocinae-Largha-150M-v1`
was trained upstream specifically on `LocalLLaMA/typed-decisions`:

| Model | Raw `all/test` Acc ↑ | Upstream curated clean Acc | KL from gold ↓ | Brier ↓ | ECE ↓ | Warm case p50 (`5` q, CPU `fp32`) | Peak RSS | Report |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `largha` (`150M-v1`) | 0.8660 (`1,732 / 2,000`) | **0.791** | 0.0710 | 0.0339 | 0.2067 | **203.3 ms** (`40.7 ms`/dec) | **1.24 GB** | [`typed-decisions-largha.md`](../benchmarks/reports/public/typed-decisions-largha.md) |

> **Transparency note:** `Phocinae/Phocinae-Largha-150M-v1`'s upstream
> 2026-10-15 model card discloses that an earlier v1.1 500-decision correction
> pool touched part of `test` (`0.9055` uncurated original-order / `0.8660`
> under OpenDecision's canonical order-invariant choice sort, vs **`0.791`** on
> the benchmark maintainers' cleaned re-score). Always quote `largha` as an
> in-domain `train`-fitted specialist on `typed-decisions` and refer to JevBench
> 231 (`126 / 231`, `54.5 %`) for its zero-shot out-of-domain accuracy.

---

## Reading the results together

- **`lightning` (`v2.0.6`)** leads zero-shot local accuracy on both public
  suites (**`208 / 231` (`90.0 %`)** on JevBench and **`0.6810`** with
  **`0.0342` ECE** on `LocalLLaMA/typed-decisions`), gaining `+7` items on
  JevBench from internal `<= 4,096`-token two-way reading while scoring all five
  `typed-decisions` questions per state in one `501.4 ms` `_packed_tree_logits`
  pass (`3.15–4.21 GB` peak Metal memory).
- **`saif` (`saif-2b-r3`)** replaces `qwen35` as the low-memory Apple-silicon
  `auto` fallback (`1.06 GB` weights, `1.79–2.31 GB` peak Metal memory at
  `4k–8k`), lifting JevBench from `139 / 231` (`60.2 %`) to **`189 / 231`
  (`81.8 %`)** at `46.9 ms` HTTP p50 and reaching **`0.6275`** zero-shot
  accuracy (`0.2653` KL, `0.0412` ECE, `221.2 ms` per 5-question case) on
  `LocalLLaMA/typed-decisions`.
- **`largha` (`150M-v1`)** provides a fast, zero-flip (`0.0 %` order
  sensitivity) CPU/ONNX `auto` default off Apple silicon: `21.9 ms` HTTP p50 on
  JevBench (`91.7 %` on `easy`, `54.5 %` overall) and `203.3 ms` per 5-question
  case (`40.7 ms`/decision) on CPU `float32` within `1.24 GB` RSS.

## Two-way reading & packed-tree shared-prefix architecture

Hybrid Qwen3.5 decoders interleave three causal `GatedDeltaNet` linear-attention
layers with one full-attention layer:

- **Single-question requests (`<= 4,096` tokens):** full-attention layers run
  unmasked (`mask=None` in MLX Metal SDPA; `is_causal=False` with unallocated
  `attention_mask=None` in PyTorch) while `GatedDeltaNet` layers retain their
  causal `ssm_mask` recurrence, verified at `load()` by an 8-token divergence
  probe (`max |Δlogit| = 1.08` on `lightning`, `0.66` on `saif`).
- **Multi-question shared-state requests (`ask` / `/v1/systemone` with `>= 2`
  questions up to `2,048` packed tokens):** `_packed_tree_logits` evaluates the
  shared state prefix once and branches all `K` question suffixes in a single
  tree-masked weight-stream pass (broadcasting the `GatedDeltaNet` conv tail and
  recurrent `ssm_state` cleanly across branches), scoring 5-question
  `typed-decisions` cases in `501.4 ms` (`lightning`) and `221.2 ms` (`saif`).
- **Vocabulary projection bound:** every decoder and `lightning_vision` pass
  projects only the final token (`hidden_states[:, -1:, :]` / `logits_to_keep=1`),
  keeping all runs comfortably inside `<= 4.50 GB` on 16 GB Apple Silicon.
